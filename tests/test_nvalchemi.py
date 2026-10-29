"""The partitioned engine reproduces the serial model.

Ported from deepmd-lr (dev-md @ 3967793, tests/test_nvalchemi.py). The
partitioner, halo, skin and memory classes are deepmd-lr's with import edits;
the long-range, evaluator, slab, mesh, shared-model and image classes compare
with MACELR's batched forward (``tests.engine_fixture.serial``) instead of
DeePMD's serial model; the depth and mode classes are new: a model with more
than one interaction layer is refused on two or more partitions and runs on
one, and the compact/masked edge axes and the retain/recompute responses
agree.

The claim is partition-count invariance: 1, 2, 4 and 8 partitions agree with
the undivided model to the floor set by GPU nondeterminism.
"""

import copy
import math

import numpy as np
import pytest
import torch
from ase import units as ase_units

from mace_lr.nvalchemi import (
    DistributedEvaluator,
    EngineModel,
    evaluate_partitioned,
    partition_system,
    to_numpy,
)
from mace_lr.nvalchemi.driver import partition_graph
from mace_lr.nvalchemi.partition import default_skin, whole_system
from tests.engine_fixture import (
    DEVICE,
    arrays_of,
    as_cluster,
    as_slab,
    atoms_of,
    build,
    engine_batch,
    engine_term,
    frame,
    frame_np,
    serial,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the model runs on GPU"
)

RCUT = 6.0
PARTITION_COUNTS = [1, 2, 4, 8]


def run_partitioned(model, coord, atype, cell, pbc=(True, True, True), **kwargs):
    """``evaluate_partitioned`` with the system's long-range term supplied."""
    kwargs.setdefault("long_range_energy", engine_term(model, np.asarray(cell), pbc))
    return evaluate_partitioned(model, coord, atype, cell, pbc=pbc, **kwargs)


def shifted(coord, cell, n_moved=12, seed=0, reach=3):
    """Random atoms moved by random lattice vectors, up to `reach` cells."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(coord), n_moved, replace=False)
    out = np.array(coord, dtype=np.float64, copy=True)
    out[idx] += rng.integers(-reach, reach + 1, size=(n_moved, 3)) @ cell
    return out


@pytest.fixture(scope="module")
def system():
    """A periodic box big enough that partitions are non-trivial: the numpy
    arrays, then the same frame as tensors."""
    return (*frame_np(n_mol=16, box=14.0), *frame(n_mol=16, box=14.0))


@pytest.fixture(scope="module")
def sr_model():
    """The short-range model, shared: the classes using it only evaluate it."""
    return build(long_range=False)


@pytest.fixture(scope="module")
def lr_model():
    """The long-range model, shared: the classes using it only evaluate it."""
    return build(long_range=True)


class TestPartitioner:
    @pytest.mark.parametrize("whole", [False, True])
    def test_late_views_follow_the_latest_cell(self, system, whole):
        coord, _, cell, *_ = system
        part = (
            whole_system(len(coord), True, cell)
            if whole
            else partition_system(coord + cell[0], cell, RCUT, 2)[0]
        )
        early = part.views(DEVICE, torch.float32)
        h = torch.as_tensor(cell * 1.0017, device=DEVICE)
        part.set_cell_device(h)
        for view in (early, part.views(DEVICE)):
            for shift, image in (
                ("shift", "ghost_image"),
                ("owned_shift", "owned_image"),
            ):
                torch.testing.assert_close(
                    view[shift], view[image] @ h.to(view[shift].dtype)
                )
            if whole:
                torch.testing.assert_close(view["cell"], h[None], rtol=0, atol=0)
        # A host update supersedes the previous device cell, including for
        # views first requested afterwards on another device.
        new_cell = cell * 1.0023
        part.set_cell(new_cell)
        late = part.views("cpu")
        np.testing.assert_allclose(late["shift"], part.ghost_image @ new_cell)
        if whole:
            np.testing.assert_array_equal(late["cell"][0], new_cell)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    def test_a_bare_cuda_device_is_the_current_one(self, system):
        # `devices=["cuda"]` used to fail the list's device check against
        # the views' `cuda:0`.
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            build(), atype, cell, devices=["cuda"], memory_headroom=None
        )
        assert ev.devices == [f"cuda:{torch.cuda.current_device()}"]
        ev(coord)

    def test_a_bare_cuda_device_works_in_the_driver(self, system):
        """The driver normalises devices as the evaluator does: a bare
        ``"cuda"`` is the current device, for the search and the replicas."""
        from mace_lr.nvalchemi.driver import device_replicas

        coord, atype, cell, *_ = system
        model = build()
        indexed = to_numpy(run_partitioned(model, coord, atype, cell, devices=[DEVICE]))
        bare = to_numpy(run_partitioned(model, coord, atype, cell, devices=["cuda"]))
        assert bare["energy"] == pytest.approx(indexed["energy"], abs=1e-10)
        engine = EngineModel(model)
        assert list(device_replicas(engine, ["cuda"]).values()) == [engine]
        part = whole_system(len(coord), True, cell)
        graph, _types, _coord = partition_graph(part, coord, atype, RCUT, "cuda")
        assert graph.edge_index.shape[1] > 0

    def test_owned_sets_tile_the_system(self, system):
        """Every atom owned exactly once -- no gaps, no duplicates."""
        coord, _, cell, *_ = system
        for n in PARTITION_COUNTS:
            owned = np.concatenate(
                [p.owned for p in partition_system(coord, cell, RCUT, n)]
            )
            assert np.array_equal(np.sort(owned), np.arange(len(coord)))

    def test_halo_contains_every_neighbour(self, system):
        """The halo must be complete: for each owned atom, every atom within
        rcut (under any periodic image) has to be present as a node. A halo
        one atom too narrow silently changes the forces."""
        coord, _, cell, *_ = system
        inverse = np.linalg.inv(cell)
        for part in partition_system(coord, cell, RCUT, 4):
            nodes = part.coordinates(coord)
            for atom in part.owned:
                delta = coord[atom] - coord
                frac = delta @ inverse
                delta = (frac - np.round(frac)) @ cell
                within = np.flatnonzero(np.linalg.norm(delta, axis=1) < RCUT)
                for neighbour in within:
                    separation = np.linalg.norm(nodes - coord[atom], axis=1)
                    present = np.any(
                        (separation < RCUT + 1e-6) & (part.global_ids() == neighbour)
                    )
                    assert present, (
                        f"atom {neighbour} is within rcut of owned atom "
                        f"{atom} but is absent from the partition"
                    )

    def test_single_partition_still_has_periodic_ghosts(self, system):
        """One partition owns everything but is not a special case.

        The subgraph is built non-periodically, so periodic images still have
        to appear as ghosts. Short-circuiting this dropped every interaction
        across the boundary and cost 0.4 eV on a 48-atom box.
        """
        coord, _, cell, *_ = system
        (part,) = partition_system(coord, cell, RCUT, 1)
        assert part.n_owned == len(coord)
        assert len(part.ghost) > 0

    def test_every_edge_belongs_to_exactly_one_partition(self, system):
        """The invariant that makes the assembled sum exact.

        A subgraph keeps only edges whose destination it owns, so summing
        over partitions counts each edge once. Keeping ghost-to-ghost edges
        would double-count them.
        """
        coord, atype, cell, *_ = system
        seen = {}
        for n in PARTITION_COUNTS:
            total = 0
            for part in partition_system(coord, cell, RCUT, n):
                graph, _, _ = partition_graph(part, coord, atype, RCUT, DEVICE)
                total += int(graph.edge_mask.sum())
            seen[n] = total
        assert len(set(seen.values())) == 1, (
            f"edge count depends on partitioning: {seen}"
        )

    @pytest.mark.parametrize("n", [0, -1])
    def test_rejects_bad_partition_counts(self, system, n):
        coord, _, cell, *_ = system
        with pytest.raises(ValueError, match="n_partitions"):
            partition_system(coord, cell, RCUT, n)

    def test_rejects_more_partitions_than_atoms(self, system):
        coord, _, cell, *_ = system
        with pytest.raises(ValueError, match="only .* atoms"):
            partition_system(coord, cell, RCUT, len(coord) + 1)


class TestHaloMatchesABallQuery:
    """The rebuild's ghost set is exactly "every image within the halo of an
    owned atom" -- the definition, computed here the slow way as a reference.

    The rebuild used to compute it that way too, with a ball query returning a
    Python list of neighbours per owned atom; at 98,304 atoms that was 2.3 s of
    a serial host step. It now filters images through the owned atoms'
    fractional bounding box grown by the halo, then keeps those whose nearest
    owned atom is in range. Same set, same order, byte for byte.
    """

    @staticmethod
    def reference(coord, cell, rcut, parts, pbc, skin):
        from itertools import product

        from scipy.spatial import cKDTree

        mine = partition_system(coord, cell, rcut, parts, pbc, skin=skin)
        # The definition applies to the atoms folded into the cell: an image of
        # an atom is the same atom however far it has wandered, and the nodes
        # are then expressed back relative to the coordinates handed in.
        n = np.where(np.asarray(pbc), np.floor(coord @ np.linalg.inv(cell)), 0.0)
        fold = n @ cell
        coord = coord - fold
        halo = rcut + skin
        volume = abs(np.linalg.det(cell))
        ranges = []
        for axis in range(3):
            if not pbc[axis]:
                ranges.append([0])
                continue
            other = [cell[i] for i in range(3) if i != axis]
            n = int(np.ceil(halo / (volume / np.linalg.norm(np.cross(*other)))))
            ranges.append(list(range(-n, n + 1)))
        offsets = np.array(list(product(*ranges)), dtype=int) @ cell
        images = (coord[None] + offsets[:, None]).reshape(-1, 3)
        atom = np.tile(np.arange(len(coord)), len(offsets))
        shift = np.repeat(offsets, len(coord), axis=0)
        tree = cKDTree(images)
        for part in mine:
            near = tree.query_ball_point(coord[part.owned], r=halo)
            cand = np.unique(np.concatenate([np.asarray(x, dtype=int) for x in near]))
            self_copy = np.isin(atom[cand], part.owned) & (
                np.abs(shift[cand]).sum(axis=1) == 0
            )
            ghosts = cand[~self_copy]
            np.testing.assert_array_equal(part.ghost, atom[ghosts])
            np.testing.assert_array_equal(
                part.ghost_shift, shift[ghosts] - fold[atom[ghosts]]
            )
            np.testing.assert_array_equal(part.owned_shift, -fold[part.owned])

    @pytest.mark.parametrize("parts", [1, 2, 3])
    @pytest.mark.parametrize("skin", [0.0, 2.0])
    def test_periodic_box(self, system, parts, skin):
        coord, _atype, cell, *_ = system
        self.reference(
            np.asarray(coord), np.asarray(cell), RCUT, parts, (True, True, True), skin
        )

    @pytest.mark.parametrize("parts", [1, 2, 3])
    def test_unwrapped_box(self, system, parts):
        """Atoms several cell lengths out, as an integrator leaves them."""
        coord, _atype, cell, *_ = system
        moved = shifted(np.asarray(coord), np.asarray(cell))
        self.reference(moved, np.asarray(cell), RCUT, parts, (True, True, True), 2.0)

    def test_unwrapped_drifted_coordinates(self, system):
        """MD positions leave the cell; the bounding box must follow them."""
        coord, _atype, cell, *_ = system
        rng = np.random.default_rng(0)
        drifted = np.asarray(coord) + rng.normal(0, 3.0, np.shape(coord)) + [30, -20, 5]
        self.reference(drifted, np.asarray(cell), RCUT, 2, (True, True, True), 1.0)

    def test_triclinic_cell(self, system):
        coord, _atype, cell, *_ = system
        cell = np.asarray(cell, dtype=float)
        tilted = cell.copy()
        tilted[1, 0] += 0.4 * cell[0, 0]
        tilted[2, 1] += 0.3 * cell[1, 1]
        coord = np.asarray(coord) @ np.linalg.inv(cell) @ tilted
        self.reference(coord, tilted, RCUT, 2, (True, True, True), 1.5)

    def test_non_periodic_axis(self, system):
        coord, _atype, cell, *_ = system
        self.reference(
            np.asarray(coord), np.asarray(cell), RCUT, 2, (True, True, False), 1.0
        )


class TestSkinDefault:
    """The skin is a cost knob, and a constant is the wrong setting for it.

    Measured on two A40s at 98,304 atoms: skin 1.0 spent 76 % of every step
    rebuilding the decomposition and capped the two-GPU speed-up at 1.14x;
    skin 4.0 ran 3.4x faster and lifted the ceiling to 1.9x. On a couple of
    thousand atoms the trade reverses. So the default scales with geometry.
    """

    def test_auto_grows_with_the_cell_and_shrinks_with_partitions(self):
        small = np.diag([24.86] * 3)
        large = np.diag([99.43] * 3)
        assert default_skin(small, 6.0, 1) < default_skin(large, 6.0, 1)
        assert default_skin(large, 6.0, 4) < default_skin(large, 6.0, 1)

    def test_auto_matches_the_measured_optimum_at_98k_atoms(self):
        """The 99.43 A box is the 98,304-atom system the profile was run on."""
        assert default_skin(np.diag([99.43] * 3), 6.0, 1) == pytest.approx(4.3, abs=0.4)

    def test_halo_inflation_stays_within_the_tolerance(self):
        from mace_lr.nvalchemi.partition import decomposition_grid

        cell = np.diag([99.43] * 3)
        for parts in (1, 2, 4, 8):
            skin = default_skin(cell, 6.0, parts, tolerance=0.25)
            edges = np.array([99.43] * 3) / np.array(
                decomposition_grid(cell, parts, 6.0), dtype=float
            )
            base = edges + 12.0
            assert float(np.prod((base + 2 * skin) / base)) <= 1.25 + 1e-9

    def test_bracket_grows_for_an_anisotropic_cell(self):
        """Half the shortest edge is not a bracket, only a guess.

        With edges [100, 100, 1] even a skin of 0.5 stays far inside the
        tolerance, so a fixed upper bound would return that cap instead of the
        largest admissible skin.
        """
        cell = np.diag([100.0, 100.0, 1.0])
        skin = default_skin(cell, 6.0, 1)
        assert skin > 0.5 * 1.0
        base = np.array([100.0, 100.0, 1.0]) + 12.0
        assert float(np.prod((base + 2 * skin) / base)) == pytest.approx(1.25, abs=1e-6)

    def test_auto_follows_the_cell_through_set_cell(self, sr_model, system):
        """A barostat replaces the cell; the rule reads the cell."""
        _coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE], memory_headroom=None
        )
        before = ev.skin
        ev.set_cell(cell * 2.0)
        assert ev.skin > before
        assert ev.skin == pytest.approx(default_skin(cell * 2.0, ev._rcut, 1))
        ev.set_cell(cell)
        assert ev.skin == pytest.approx(before)

    def test_an_explicit_skin_is_not_touched_by_set_cell(self, sr_model, system):
        _coord, atype, cell, *_ = system
        ev = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE], skin=2.5)
        ev.set_cell(cell * 2.0)
        assert ev.skin == 2.5

    def test_rejects_an_unknown_string(self, sr_model, system):
        _coord, atype, cell, *_ = system
        with pytest.raises(ValueError, match="number or 'auto'"):
            DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE], skin="wide")


class TestSkinIsFittedToMemory:
    """The halo is chosen from a measurement, not from a guess about bytes.

    The geometry rule knows how many nodes a skin costs. What a node costs in
    bytes belongs to the model and spans a factor of thirty: 755 kB per node
    for an uncompressed long-range model against 24.3 kB compressed, measured
    on this machine. So the first evaluation is a probe at the floor skin, and
    the skin the rest of the run uses is the largest one whose extrapolated
    footprint fits the budget -- never more than the geometry rule asks for.

    Halo semantics, so two partitions of one device: on one device the GPU
    list has no halo, the node count is the atom count whatever the skin, and
    the probe does not run.
    """

    @staticmethod
    def _pin_memory(monkeypatch, peak, free, reserved=0):
        """Fix the three device numbers the fit reads."""
        monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: peak)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: reserved)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d=None: (free, free))

    def test_the_probe_runs_at_the_floor_then_the_rule_decides(self, system, sr_model):
        from mace_lr.nvalchemi.evaluator import MIN_AUTO_SKIN

        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE] * 2)
        assert ev.skin == pytest.approx(MIN_AUTO_SKIN)
        ev(coord)
        # This device has room to spare, so the geometry rule still decides.
        assert ev.skin == pytest.approx(default_skin(cell, ev._rcut, 2))
        assert ev.bytes_per_node is not None and ev.bytes_per_node > 0
        rebuilds = ev.rebuild_count
        ev(coord)
        assert ev.rebuild_count == rebuilds + 1, "the probe halo must be replaced"

    def test_a_budget_that_does_not_fit_caps_the_halo(self, system, sr_model):
        from mace_lr.nvalchemi.evaluator import MIN_AUTO_SKIN

        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=1e-6
        )
        with pytest.warns(RuntimeWarning, match="does not fit"):
            ev(coord)
        assert ev.skin == pytest.approx(MIN_AUTO_SKIN)
        assert ev.skin < default_skin(cell, ev._rcut, 2)

    def test_the_fitted_skin_is_the_arithmetic_it_claims(
        self, system, sr_model, monkeypatch
    ):
        """A budget of twice the probe's footprint buys twice the nodes."""
        from mace_lr.nvalchemi.evaluator import MIN_AUTO_SKIN
        from mace_lr.nvalchemi.partition import (
            halo_node_ratio,
            skin_for_node_ratio,
        )

        coord, atype, cell, *_ = system
        peak, free = 8 * 2**30, 20 * 2**30
        headroom = 0.8
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=headroom
        )
        self._pin_memory(monkeypatch, peak=peak, free=free)
        ev(coord)
        ratio = headroom * free / peak
        expected = min(
            skin_for_node_ratio(cell, ev._rcut, 2, ratio, skin_from=MIN_AUTO_SKIN),
            default_skin(cell, ev._rcut, 2),
        )
        assert ev.skin == pytest.approx(expected, rel=1e-6)
        # and the prediction that skin encodes: at most `ratio` times the
        # nodes the probe actually counted.
        got = halo_node_ratio(cell, ev._rcut, 2, ev.skin, MIN_AUTO_SKIN)
        assert got <= ratio + 1e-9

    def test_a_tight_budget_binds_before_the_geometry_rule(
        self, system, sr_model, monkeypatch
    ):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE] * 2)
        self._pin_memory(monkeypatch, peak=8 * 2**30, free=int(8.5 * 2**30))
        with pytest.warns(RuntimeWarning, match="does not fit"):
            ev(coord)
        assert ev.skin < default_skin(cell, ev._rcut, 2)

    def test_none_skips_the_probe_entirely(self, system, sr_model):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        assert ev.skin == pytest.approx(default_skin(cell, ev._rcut, 2))
        ev(coord)
        assert ev.bytes_per_node is None
        assert ev.skin == pytest.approx(default_skin(cell, ev._rcut, 2))

    def test_an_explicit_skin_is_never_probed(self, system, sr_model):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE] * 2, skin=2.5)
        assert ev.skin == 2.5
        ev(coord)
        assert ev.skin == 2.5
        assert ev.bytes_per_node is None

    def test_the_probe_changes_no_numbers(self, system, sr_model):
        """A halo only has to cover the cutoff; its thickness is a cost knob."""
        coord, atype, cell, *_ = system
        plain = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        want_e, want_f = plain(coord)
        want_f = want_f.clone()
        probed = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE] * 2)
        probed(coord)
        energy, forces = probed(coord)
        assert energy == pytest.approx(want_e, abs=1e-9)
        np.testing.assert_allclose(
            forces.cpu().numpy(), want_f.cpu().numpy(), atol=1e-10
        )

    def test_a_nonsensical_headroom_is_refused(self, system, sr_model):
        _coord, atype, cell, *_ = system
        for bad in (0.0, -0.5, 1.5):
            with pytest.raises(ValueError, match="memory_headroom"):
                DistributedEvaluator(
                    sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=bad
                )


class TestSkinBacksOffWhenMemoryRunsOut:
    """The halo is the one part of the footprint this class chooses.

    The geometry rule sizes it blind to bytes: the same 25 % of extra nodes
    whether a node costs a compressed descriptor's memory or an uncompressed
    one's several times that. At 98,304 atoms on eight devices that was the
    difference between running and an out-of-memory, where the old fixed 1 A
    skin fitted. Predicting the footprint means guessing bytes per node for a
    model this class never inspects; reacting to it does not.

    Two partitions of one device: on one device there is no halo to give
    back, and an out-of-memory is raised as it is.
    """

    @staticmethod
    def _fail_n_times(monkeypatch, failures, error=None):
        """Make the first ``failures`` evaluations report an out-of-memory."""
        from mace_lr.nvalchemi import evaluator as ev_mod

        real = ev_mod.evaluate_partitioned
        left = {"n": failures}

        def fake(*args, **kwargs):
            if left["n"]:
                left["n"] -= 1
                raise error or torch.cuda.OutOfMemoryError("CUDA out of memory")
            return real(*args, **kwargs)

        monkeypatch.setattr(ev_mod, "evaluate_partitioned", fake)
        return left

    def test_the_halo_shrinks_and_the_step_still_completes(
        self, system, sr_model, monkeypatch
    ):
        coord, atype, cell, *_ = system
        reference = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        want_energy, want_forces = reference(coord)
        want_forces = want_forces.clone()

        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        before = ev.skin
        self._fail_n_times(monkeypatch, 1)
        with pytest.warns(RuntimeWarning, match="out of memory"):
            energy, forces = ev(coord)
        assert ev.skin == pytest.approx(0.5 * before)
        assert ev.skin_backoffs == 1
        assert energy == pytest.approx(want_energy, abs=1e-9)
        np.testing.assert_allclose(
            forces.cpu().numpy(), want_forces.cpu().numpy(), atol=1e-10
        )

    def test_it_keeps_halving_until_it_fits(self, system, sr_model, monkeypatch):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        before = ev.skin
        self._fail_n_times(monkeypatch, 3)
        with pytest.warns(RuntimeWarning):
            ev(coord)
        assert ev.skin == pytest.approx(before / 8)
        assert ev.skin_backoffs == 3

    def test_the_new_ceiling_survives_a_barostat(self, system, sr_model, monkeypatch):
        """`set_cell` re-runs the geometry rule, which must not climb back."""
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        self._fail_n_times(monkeypatch, 1)
        with pytest.warns(RuntimeWarning):
            ev(coord)
        capped = ev.skin
        ev.set_cell(cell * 2.0)
        assert ev.skin == pytest.approx(capped)
        assert default_skin(cell * 2.0, ev._rcut, 2) > capped

    def test_an_explicit_skin_is_the_callers_and_is_not_touched(
        self, system, sr_model, monkeypatch
    ):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(sr_model, atype, cell, devices=[DEVICE] * 2, skin=2.5)
        self._fail_n_times(monkeypatch, 1)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            ev(coord)
        assert ev.skin == 2.5
        assert ev.skin_backoffs == 0

    def test_the_floor_ends_the_backoff_rather_than_looping(
        self, system, sr_model, monkeypatch
    ):
        """Below the floor the halo is not what is filling the device."""
        from mace_lr.nvalchemi.evaluator import MIN_AUTO_SKIN

        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        self._fail_n_times(monkeypatch, 10**6)
        with (
            pytest.warns(RuntimeWarning, match="floor"),
            pytest.raises(torch.cuda.OutOfMemoryError),
        ):
            ev(coord)
        assert ev.skin == pytest.approx(MIN_AUTO_SKIN)

    def test_any_other_failure_is_not_swallowed(self, system, sr_model, monkeypatch):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        before = ev.skin
        self._fail_n_times(monkeypatch, 1, error=ValueError("not a memory problem"))
        with pytest.raises(ValueError, match="not a memory problem"):
            ev(coord)
        assert ev.skin == before
        assert ev.skin_backoffs == 0

    def test_a_plain_runtime_error_about_memory_counts(
        self, system, sr_model, monkeypatch
    ):
        """warp and the allocator behind the search raise a bare RuntimeError."""
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            sr_model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        self._fail_n_times(
            monkeypatch, 1, error=RuntimeError("Failed to allocate 4 GiB on cuda:0")
        )
        with pytest.warns(RuntimeWarning):
            ev(coord)
        assert ev.skin_backoffs == 1


class TestGatherIsOnTheDevice:
    """One assembly path, and it ends on the gather device.

    The per-partition results used to be pulled to the host and scatter-added
    with `np.add.at`, which synchronised every device once per partition per
    step. Now `index_add_` runs on the gather device and the result is handed
    back as tensors; the only download is the caller's explicit `to_numpy`.
    Pinned here because a well-meaning `.cpu()` anywhere in the gather would
    silently restore the sync while every other test still passed.
    """

    def test_results_are_tensors_on_the_gather_device(self, system, lr_model):
        coord, atype, cell, *_ = system
        out = run_partitioned(
            lr_model,
            coord,
            atype,
            cell,
            n_partitions=2,
            devices=[DEVICE] * 2,
            compute_born=True,
            compute_virial=False,
            report_terms=True,
        )
        expected = torch.device(DEVICE)
        for key in (
            "force",
            "atom_energy",
            "charge",
            "born_charge",
            "force_long_range",
            "force_charge_response",
            "dE_dq",
        ):
            value = out[key]
            assert isinstance(value, torch.Tensor), f"{key} is {type(value).__name__}"
            assert value.device.type == expected.type, f"{key} on {value.device}"
        assert out["energy"].ndim == 0
        assert out["force"].shape == (len(coord), 3)

    def test_to_numpy_converts_arrays_and_scalars(self, system, lr_model):
        coord, atype, cell, *_ = system
        out = run_partitioned(
            lr_model, coord, atype, cell, n_partitions=2, devices=[DEVICE] * 2
        )
        host = to_numpy(out)
        assert isinstance(host["force"], np.ndarray)
        assert isinstance(host["energy"], float)
        assert host["energy"] == pytest.approx(float(out["energy"]))
        np.testing.assert_allclose(host["force"], out["force"].cpu().numpy())

    def test_the_gather_never_calls_numpy_scatter(self, system, lr_model, monkeypatch):
        """`np.add.at` in the gather is the regression this class exists for."""
        import numpy as real_np

        def refuse(*args, **kwargs):
            raise AssertionError("the gather scattered on the host")

        monkeypatch.setattr(real_np.add, "at", refuse)
        coord, atype, cell, *_ = system
        out = run_partitioned(
            lr_model,
            coord,
            atype,
            cell,
            n_partitions=2,
            devices=[DEVICE] * 2,
            compute_born=True,
        )
        assert torch.isfinite(out["force"]).all()


class TestPartitionCountInvariance:
    """Short range: every partition count equals the batched model."""

    def test_energy_force_and_atom_energies_match_serial(self, system):
        coord, atype, cell, *_ = system
        model = build(long_range=False)
        ref = serial(model, coord, atype, cell)
        for n in PARTITION_COUNTS:
            out = to_numpy(
                run_partitioned(
                    model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n
                )
            )
            assert abs(out["energy"] - ref["energy"]) <= 1e-9, n
            assert np.abs(out["force"] - ref["force"]).max() <= 1e-9, n
            assert np.abs(out["atom_energy"] - ref["atom_energy"]).max() <= 1e-9, n

    def test_rejects_device_count_mismatch(self, system):
        coord, atype, cell, *_ = system
        with pytest.raises(ValueError, match="one device per partition"):
            run_partitioned(
                build(long_range=False),
                coord,
                atype,
                cell,
                n_partitions=4,
                devices=[DEVICE],
            )


class TestGatheredLongRange:
    """The reciprocal term is gathered, the charges partitioned, the projection global."""

    @pytest.fixture(scope="class")
    def joint(self, system):
        model = build(long_range=True)
        coord, atype, cell, *_ = system
        return model, serial(model, coord, atype, cell, compute_virial=True)

    @pytest.mark.parametrize("n", PARTITION_COUNTS)
    def test_charges_energy_and_force_match_serial(self, system, joint, n):
        coord, atype, cell, *_ = system
        model, ref = joint
        out = to_numpy(
            run_partitioned(
                model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n
            )
        )
        assert np.abs(out["charge"] - ref["charge"]).max() < 1e-10
        assert abs(out["charge"].sum()) < 1e-10
        assert abs(out["energy_long_range"] - ref["energy_long_range"]) < 1e-9
        assert abs(out["energy"] - ref["energy"]) < 1e-8
        assert np.abs(out["force"] - ref["force"]).max() < 1e-8

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_virial_matches_serial(self, system, joint, n):
        coord, atype, cell, *_ = system
        model, ref = joint
        out = to_numpy(
            run_partitioned(
                model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
                compute_virial=True,
            )
        )  # fmt: skip
        assert np.abs(out["virial"] - ref["virial"]).max() < 1e-7

    def test_terms_add_up_and_the_response_is_not_small(self, system, joint):
        coord, atype, cell, *_ = system
        model, _ = joint
        kw = dict(n_partitions=4, devices=[DEVICE] * 4, compute_virial=True)
        terms = to_numpy(
            run_partitioned(model, coord, atype, cell, report_terms=True, **kw)
        )
        plain = to_numpy(run_partitioned(model, coord, atype, cell, **kw))
        total = (
            terms["force_short_range"]
            + terms["force_long_range"]
            + terms["force_charge_response"]
        )
        np.testing.assert_allclose(total, plain["force"], atol=1e-10)
        np.testing.assert_allclose(terms["force"], plain["force"], atol=1e-10)
        vsum = (
            terms["virial_short_range"]
            + terms["virial_long_range"]
            + terms["virial_charge_response"]
        )
        np.testing.assert_allclose(vsum, plain["virial"], atol=1e-10)
        assert np.abs(terms["force_charge_response"]).max() > 0.0
        assert np.abs(terms["dE_dq"]).max() > 1e-6

    @pytest.mark.parametrize("n", [1, 4])
    def test_assembled_force_is_the_gradient_of_the_assembled_energy(
        self, system, joint, n
    ):
        """FD of the partitioned pipeline against itself, with the exact Ewald sum."""
        coord, atype, cell, *_ = system
        model, _ = joint
        term = engine_term(model, cell, settings={"method": "ewald", "accuracy": 1e-10})

        def run(x):
            return to_numpy(
                run_partitioned(
                    model, x, atype, cell, n_partitions=n, devices=[DEVICE] * n,
                    long_range_energy=term,
                )
            )  # fmt: skip

        force = run(coord)["force"]
        step = 1e-5
        for atom in range(0, len(coord), 11):
            for axis in range(3):
                plus, minus = coord.copy(), coord.copy()
                plus[atom, axis] += step
                minus[atom, axis] -= step
                numeric = -(run(plus)["energy"] - run(minus)["energy"]) / (2 * step)
                assert abs(numeric - force[atom, axis]) < 1e-6

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_assembled_virial_is_the_strain_derivative(self, system, joint, n):
        coord, atype, cell, *_ = system
        model, _ = joint
        term = engine_term(model, cell, settings={"method": "ewald", "accuracy": 1e-10})

        def energy(x, box):
            t = engine_term(model, box, settings={"method": "ewald", "accuracy": 1e-10})
            return to_numpy(
                run_partitioned(
                    model, x, atype, box, n_partitions=n, devices=[DEVICE] * n,
                    long_range_energy=t,
                )
            )["energy"]  # fmt: skip

        analytic = to_numpy(
            run_partitioned(
                model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
                compute_virial=True, long_range_energy=term,
            )
        )["virial"]  # fmt: skip
        step = 1e-5
        numeric = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                delta = np.zeros((3, 3))
                delta[i, j] = step
                delta = 0.5 * (delta + delta.T)
                e = []
                for sign in (1.0, -1.0):
                    strain = np.eye(3) + sign * delta
                    e.append(energy(coord @ strain.T, cell @ strain.T))
                numeric[i, j] = -(e[0] - e[1]) / (2 * step)
        worst = float(np.abs(analytic - numeric).max())
        assert worst < 2e-5 * max(abs(np.trace(numeric)), 1.0), worst

    @pytest.mark.parametrize("total", [1.0, -1.0])
    def test_a_charged_cell(self, system, total):
        coord, atype, cell, *_ = system
        model = build()
        ref = serial(model, coord, atype, cell, total_charge=total)
        ev = DistributedEvaluator(
            model,
            atype,
            cell,
            devices=[DEVICE] * 2,
            total_charge=total,
            memory_headroom=None,
        )
        e, f = ev(coord)
        assert e == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)
        assert np.asarray(ev.results["charge"]).sum() == pytest.approx(total, abs=1e-10)

    def test_the_trained_charge_filter_is_applied(self, system):
        coord, atype, cell, *_ = system
        plain = build()
        q = np.abs(serial(plain, coord, atype, cell)["charge"])
        c_t = float(np.median(q))
        lr = copy.deepcopy(plain.lr_arguments)
        lr["charge_filter"] = [c_t, 0.5 * c_t]
        model = build(lr_arguments=lr)
        ref = serial(model, coord, atype, cell)
        assert (ref["charge"] == 0).any()
        ev = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE] * 2, memory_headroom=None
        )
        e, f = ev(coord)
        assert e == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)
        np.testing.assert_array_equal(
            np.asarray(ev.results["charge"]) == 0, ref["charge"] == 0
        )
        off = DistributedEvaluator(
            model,
            atype,
            cell,
            devices=[DEVICE],
            charge_filter=False,
            memory_headroom=None,
        )
        off(coord)
        assert not (np.asarray(off.results["charge"]) == 0).any()


class TestDistributedEvaluator:
    @staticmethod
    def _driver(model, system, **kwargs):
        kwargs.setdefault("devices", [str(DEVICE)])
        kwargs.setdefault("memory_headroom", None)
        return DistributedEvaluator(model, system[1], system[2], **kwargs)

    def test_matches_the_batched_model(self, lr_model, system):
        coord, atype, cell, *_ = system
        ref = serial(lr_model, coord, atype, cell, compute_virial=True)
        driver = self._driver(lr_model, system, compute_virial=True)
        energy, forces = driver(coord)
        assert abs(energy - ref["energy"]) < 1e-8
        assert np.abs(forces.cpu().numpy() - ref["force"]).max() < 1e-8
        assert np.abs(driver.virial - ref["virial"]).max() < 1e-7
        assert np.abs(driver.virial - driver.virial.T).max() < 1e-10
        expected = -driver.virial / abs(np.linalg.det(system[2]))
        assert np.abs(driver.stress - expected).max() < 1e-14

    def test_accepts_a_torch_tensor_and_returns_one_on_the_model_device(
        self, lr_model, system
    ):
        driver = self._driver(lr_model, system)
        _, forces = driver(torch.tensor(system[0], dtype=torch.float64, device=DEVICE))
        assert forces.device == next(lr_model.parameters()).device
        assert forces.dtype == torch.float64 and forces.shape == (driver.n_atoms, 3)

    def test_rejects_bad_input(self, lr_model, system):
        driver = self._driver(lr_model, system)
        with pytest.raises(ValueError, match="expected positions of shape"):
            driver(system[0][:-1])
        with pytest.raises(ValueError, match="at least one device"):
            self._driver(lr_model, system, devices=[])
        with pytest.raises(ValueError, match="skin must be non-negative"):
            self._driver(lr_model, system, skin=-1.0)
        with pytest.raises(ValueError, match="type map"):
            DistributedEvaluator(lr_model, system[1] + 5, system[2], devices=[DEVICE])

    def test_results_and_masses(self, lr_model, system):
        driver = self._driver(lr_model, system)
        driver(system[0])
        for key in ("energy_short_range", "energy_long_range", "charge", "dE_dq"):
            assert key in driver.results
        masses = driver.masses()
        assert masses[:3] == pytest.approx([15.999, 1.008, 1.008], abs=0.01)
        assert driver.virial is None and driver.stress is None

    def test_reused_halo_and_forced_rebuilds_change_nothing(self, lr_model, system):
        coord = system[0]
        cached = self._driver(lr_model, system, devices=[DEVICE] * 2, skin=5.0)
        eager = self._driver(
            lr_model, system, devices=[DEVICE] * 2, skin=5.0, repartition_every=1
        )
        rng = np.random.default_rng(1)
        for _ in range(4):
            coord = coord + rng.normal(0, 0.02, coord.shape)
            _, a = cached(coord)
            a = a.clone()
            _, b = eager(coord)
            assert np.abs(a.cpu().numpy() - b.cpu().numpy()).max() < 1e-8
        assert eager.rebuild_count > cached.rebuild_count

    @pytest.mark.parametrize("n", PARTITION_COUNTS)
    def test_virial_is_partition_count_invariant(self, lr_model, system, n):
        driver = self._driver(
            lr_model, system, devices=[str(DEVICE)] * n, compute_virial=True
        )
        driver(system[0])
        single = self._driver(lr_model, system, compute_virial=True)
        single(system[0])
        assert np.abs(driver.virial - single.virial).max() < 1e-10

    def test_drives_an_nvalchemiops_integrator(self, lr_model, system):
        import warp as wp
        from nvalchemiops.dynamics.integrators import (
            velocity_verlet_position_update,
            velocity_verlet_velocity_finalize,
        )

        driver = self._driver(lr_model, system, devices=[DEVICE] * 2, skin=1.0)
        positions = torch.tensor(
            system[0], dtype=torch.float64, device=DEVICE
        ).contiguous()
        velocities = torch.zeros_like(positions)
        masses = torch.tensor(driver.masses(), dtype=torch.float64, device=DEVICE)
        dt = torch.tensor([0.25 * ase_units.fs], dtype=torch.float64, device=DEVICE)
        energy, forces = driver(positions)

        def vec(t):
            return wp.from_torch(t, dtype=wp.vec3d)

        def kinetic():
            return float(0.5 * (masses.unsqueeze(-1) * velocities**2).sum())

        start = energy + kinetic()
        for _ in range(20):
            velocity_verlet_position_update(
                vec(positions), vec(velocities), vec(forces), wp.from_torch(masses),
                wp.from_torch(dt),
            )  # fmt: skip
            energy, forces = driver(positions)
            velocity_verlet_velocity_finalize(
                vec(velocities), vec(forces), wp.from_torch(masses), wp.from_torch(dt)
            )
            wp.synchronize()
        drift = abs(energy + kinetic() - start) / driver.n_atoms * 1000
        assert drift < 1.0, f"drift {drift:.4f} meV/atom over 20 steps"


class TestDepth:
    """Partitioning is one-hop: a MACE that sees further runs on one device only,
    a two-layer model with the local block partitions like a one-layer one."""

    @pytest.mark.parametrize("head", ["pt_head", "Default"])
    def test_disabled_head_matches_the_batched_model(self, head):
        from tests.engine_fixture import LONG_RANGE

        heads = ["pt_head", "Default"]
        model = build(
            heads=heads,
            lr_arguments={**LONG_RANGE, "heads_enabled": {head: False}},
        )
        coord, atype, cell = frame_np()
        data = engine_batch(coord, atype, cell, heads=heads, head_names=[head])
        reference = model(data, compute_force=True, compute_virials=True)
        ev = DistributedEvaluator(
            model,
            atype,
            cell,
            devices=[DEVICE],
            head=head,
            compute_virial=True,
            memory_headroom=None,
        )
        energy, forces = ev(torch.as_tensor(coord, device=DEVICE))
        assert ev.long_range_energy is None
        assert energy == pytest.approx(reference["energy"].item(), abs=1e-9)
        torch.testing.assert_close(forces, reference["forces"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            ev.virial, reference["virials"][0].detach().cpu().numpy(), rtol=0, atol=1e-9
        )

    @pytest.mark.parametrize(
        "option",
        [
            {"long_range": {"method": "ewald"}},
            {"efield": [0.0, 0.0, 0.01]},
            {"charge_filter": (0.0035, 0.0015)},
            {"compute_born": True},
        ],
        ids=["long_range", "efield", "charge_filter", "born"],
    )
    @pytest.mark.parametrize("kind", ["disabled_head", "short_range"])
    def test_refusals_without_the_long_range_term_say_why(self, kind, option):
        from tests.engine_fixture import LONG_RANGE

        if kind == "short_range":
            model, head, reason = build(long_range=False), None, "no `long_range` block"
        else:
            model = build(
                heads=["pt_head", "Default"],
                lr_arguments={**LONG_RANGE, "heads_enabled": {"Default": False}},
            )
            head = "Default"
            reason = "head 'Default' has the long-range term switched off"
        coord, atype, cell = frame_np()
        with pytest.raises(ValueError, match=reason):
            ev = DistributedEvaluator(
                model,
                atype,
                cell,
                devices=[DEVICE],
                head=head,
                memory_headroom=None,
                **option,
            )
            # Born charges are refused at the first evaluation
            ev(torch.as_tensor(coord, device=DEVICE))

    def test_two_layers_on_one_device_match_the_batched_model(self, system):
        coord, atype, cell, *_ = system
        model = build(layers=2)
        ref = serial(model, coord, atype, cell, compute_virial=True)
        ev = DistributedEvaluator(
            model,
            atype,
            cell,
            devices=[DEVICE],
            compute_virial=True,
            memory_headroom=None,
        )
        e, f = ev(coord)
        assert e == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)
        np.testing.assert_allclose(ev.virial, ref["virial"], atol=1e-7)

    def test_two_layers_on_two_partitions_are_refused(self, system):
        coord, atype, cell, *_ = system
        model = build(layers=2)
        with pytest.raises(ValueError, match="one-hop"):
            DistributedEvaluator(model, atype, cell, devices=[DEVICE] * 2)
        with pytest.raises(ValueError, match="one-hop"):
            run_partitioned(
                model, coord, atype, cell, n_partitions=2, devices=[DEVICE] * 2
            )
        with pytest.raises(ValueError, match="one-hop"):
            run_partitioned(
                build(layers=2, long_range=False), coord, atype, cell, n_partitions=2,
                devices=[DEVICE] * 2,
            )  # fmt: skip

    def test_one_partition_is_the_whole_system_for_a_deep_model(self, system):
        """One partition is the whole system, as the evaluator runs it on one
        device: no halo, so a model that sees further than one r_max gets
        every edge. A halo partition, even alone, is refused for it."""
        coord, atype, cell, *_ = system
        model = build(layers=2)
        ref = serial(model, coord, atype, cell)
        out = to_numpy(run_partitioned(model, coord, atype, cell, n_partitions=1))
        assert float(out["energy"]) == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(out["force"], ref["force"], atol=1e-8)
        halo = partition_system(coord, cell, RCUT, 1)
        with pytest.raises(ValueError, match="one-hop"):
            run_partitioned(model, coord, atype, cell, partitions=halo)

    def test_born_needs_one_hop(self, system):
        _coord, atype, cell, *_ = system
        with pytest.raises(ValueError, match="one r_max"):
            DistributedEvaluator(
                build(layers=2), atype, cell, devices=[DEVICE], compute_born=True
            )
        DistributedEvaluator(
            build(layers=2, local=True), atype, cell, devices=[DEVICE],
            compute_born=True, memory_headroom=None,
        )  # fmt: skip

    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_local_two_layers_partition_like_one_layer(self, system, n):
        """Layers 2+ strictly local: the one-r_max halo is the whole receptive field."""
        coord, atype, cell, *_ = system
        model = build(layers=2, local=True)
        ref = serial(model, coord, atype, cell, compute_virial=True)
        ev = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE] * n, compute_virial=True,
            memory_headroom=None,
        )  # fmt: skip
        e, f = ev(coord)
        assert e == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)
        np.testing.assert_allclose(ev.virial, ref["virial"], atol=1e-7)
        one = to_numpy(run_partitioned(model, coord, atype, cell, n_partitions=1))
        many = to_numpy(
            run_partitioned(
                model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n
            )
        )
        for key in ("atom_energy", "charge"):
            np.testing.assert_allclose(many[key], one[key], atol=1e-10, err_msg=key)
        twin = build(layers=2, long_range=False, local=True)
        one = to_numpy(run_partitioned(twin, coord, atype, cell, n_partitions=1))
        many = to_numpy(
            run_partitioned(
                twin, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n
            )
        )
        np.testing.assert_allclose(many["atom_energy"], one["atom_energy"], atol=1e-10)

    def test_engine_model_surface(self):
        model = build()
        engine = EngineModel(model)
        assert engine.get_type_map() == ["H", "O"] and engine.get_rcut() == 6.0
        assert engine.has_long_range and engine.num_interactions == 1
        assert engine.receptive_hops == 1
        assert EngineModel(build(layers=2)).receptive_hops == 2
        local = EngineModel(build(layers=2, local=True))
        assert local.num_interactions == 2 and local.receptive_hops == 1
        assert not EngineModel(build(long_range=False)).has_long_range
        two = build(heads=("dft", "mace"))
        assert EngineModel(two, head="mace").head_index == 1
        with pytest.raises(ValueError, match="pass head"):
            EngineModel(two)


class TestModes:
    """Compact and masked edge axes, retained and recomputed responses: same numbers."""

    @pytest.mark.parametrize("local", [False, True], ids=["one_layer", "local"])
    @pytest.mark.parametrize("n", [1, 2])
    def test_all_modes_agree(self, system, n, local):
        coord, atype, cell, *_ = system
        model = build(layers=2, local=True) if local else build()
        results = {}
        for padding in ("compact", "masked"):
            for mode in ("retain", "recompute"):
                ev = DistributedEvaluator(
                    model, atype, cell, devices=[DEVICE] * n, compute_virial=True,
                    edge_padding=padding, response_mode=mode, memory_headroom=None,
                )  # fmt: skip
                e, f = ev(coord)
                results[(padding, mode)] = (e, f.cpu().numpy().copy(), ev.virial.copy())
        e0, f0, v0 = results[("compact", "retain")]
        for key, (e, f, v) in results.items():
            assert e == pytest.approx(e0, abs=1e-10), key
            np.testing.assert_allclose(f, f0, atol=1e-10, err_msg=str(key))
            np.testing.assert_allclose(v, v0, atol=1e-10, err_msg=str(key))

    def test_bad_modes_are_refused(self, system):
        _coord, atype, cell, *_ = system
        with pytest.raises(ValueError, match="edge_padding"):
            DistributedEvaluator(
                build(), atype, cell, devices=[DEVICE], edge_padding="x"
            )
        with pytest.raises(ValueError, match="response_mode"):
            DistributedEvaluator(
                build(), atype, cell, devices=[DEVICE], response_mode="x"
            )


def slab(n_mol=16, box=14.0, vacuum=20.0):
    """The fixture's molecules as a slab: periodic in xy, open along z."""
    return arrays_of(as_slab(atoms_of(*frame(n_mol=n_mol, box=box)), vacuum))


SLAB_PBC = (True, True, False)


class TestSlab:
    @pytest.mark.parametrize("n_part", [1, 2, 4])
    def test_a_slab_matches_the_serial_model(self, n_part):
        coord, atype, cell = slab()
        model = build()
        ref = serial(model, coord, atype, cell, pbc=SLAB_PBC)
        ev = DistributedEvaluator(
            model,
            atype,
            cell,
            devices=[DEVICE] * n_part,
            pbc=SLAB_PBC,
            memory_headroom=None,
        )
        e, f = ev(coord)
        assert float(e) == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)

    def test_pbc_switches_the_slab_sum_on(self):
        coord, atype, cell = slab()
        ev = DistributedEvaluator(
            build(), atype, cell, devices=[DEVICE], pbc=SLAB_PBC, memory_headroom=None
        )
        term = ev.long_range_energy
        assert term.slab_correction is True and term.pbc == SLAB_PBC
        assert term.mesh_dimensions[2] >= math.ceil(0.8 * cell[2, 2])

    def test_an_atom_at_an_open_face_is_refused(self):
        coord, atype, cell = slab()
        near = coord.copy()
        near[0, 2] = cell[2, 2] - 0.1
        ev = DistributedEvaluator(
            build(),
            atype,
            cell,
            devices=[DEVICE] * 2,
            pbc=SLAB_PBC,
            memory_headroom=None,
        )
        with pytest.raises(ValueError, match="inside a face"):
            ev(near)
        ev = DistributedEvaluator(
            build(), atype, cell, devices=[DEVICE], pbc=SLAB_PBC, memory_headroom=None
        )
        ev(near)
        past = coord.copy()
        past[0, 2] = cell[2, 2] + 0.1
        with pytest.raises(ValueError, match="outside the cell along the open axis"):
            ev(past)

    def test_a_wire_is_refused(self):
        _coord, atype, cell = slab()
        with pytest.raises(ValueError, match="wire"):
            DistributedEvaluator(
                build(), atype, cell, devices=[DEVICE], pbc=(True, False, False)
            )


class TestMeshAndSharedModel:
    def test_a_supercell_gets_the_mesh_its_cell_needs(self):
        lr = copy.deepcopy(build().lr_arguments)
        lr["reciprocal"]["mesh_dimensions"] = [8, 8, 8]
        model = build(lr_arguments=lr)
        c, t, h = frame_np(n_mol=8, box=10.0)
        unit = DistributedEvaluator(model, t, h, devices=[DEVICE], memory_headroom=None)
        e1, f1 = unit(c)
        f1 = f1.clone()
        shifts = np.array(
            [[i, j, k] for i in range(2) for j in range(2) for k in range(2)]
        )
        c2 = np.concatenate([c + s @ h for s in shifts])
        t2, h2 = np.tile(t, len(shifts)), 2.0 * h
        big = DistributedEvaluator(
            model, t2, h2, devices=[DEVICE], memory_headroom=None
        )
        assert big.long_range_energy.mesh_dimensions == (16, 16, 16)
        e2, f2 = big(c2)
        assert float(e2) / len(t2) == pytest.approx(float(e1) / len(t), abs=1e-10)
        np.testing.assert_allclose(
            f2.cpu().numpy(), np.tile(f1.cpu().numpy(), (len(shifts), 1)), atol=1e-9
        )

    def test_evaluators_leave_the_model_alone(self, system):
        coord, atype, cell, *_ = system
        model = build()
        before = model.lr_settings.reciprocal
        DistributedEvaluator(
            model, atype, cell, devices=[DEVICE], memory_headroom=None,
            long_range={"method": "pme", "mesh_dimensions": [20, 20, 20]},
        )(coord)  # fmt: skip
        assert model.lr_settings.reciprocal == before
        with pytest.raises(ValueError, match="alpha is fixed"):
            DistributedEvaluator(
                model, atype, cell, devices=[DEVICE], long_range={"alpha": 0.1}
            )


class TestUnwrappedCoordinates:
    """No result may depend on which periodic image an atom sits in."""

    @pytest.mark.parametrize("n", PARTITION_COUNTS)
    def test_lattice_shifts_change_nothing(self, system, n):
        coord, atype, cell, *_ = system
        model = build()

        def run(x):
            return to_numpy(
                run_partitioned(
                    model, x, atype, cell, n_partitions=n, devices=[DEVICE] * n,
                    compute_virial=True,
                )
            )  # fmt: skip

        want, got = run(coord), run(shifted(coord, cell))
        for key in ("energy", "force", "charge", "virial"):
            np.testing.assert_allclose(got[key], want[key], atol=1e-9, err_msg=key)

    def test_crossing_a_face_between_rebuilds(self, system):
        coord, atype, cell, *_ = system
        model = build()
        ev = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE] * 2, skin=3.0, memory_headroom=None
        )
        walk = np.array(coord, copy=True)
        i = int(np.argmax(walk[:, 0]))
        ev(torch.as_tensor(walk, device=DEVICE))
        rebuilds = ev.rebuild_count
        for _ in range(7):
            walk[i, 0] += 0.2
            energy, forces = ev(torch.as_tensor(walk, device=DEVICE))
            wrapped = walk.copy()
            wrapped[i] -= np.floor(wrapped[i] @ np.linalg.inv(cell)) @ cell
            want = to_numpy(
                run_partitioned(model, wrapped, atype, cell, n_partitions=1)
            )
            assert energy == pytest.approx(want["energy"], abs=1e-9)
            np.testing.assert_allclose(forces.cpu().numpy(), want["force"], atol=1e-9)
        assert walk[i, 0] > cell[0, 0]
        assert ev.rebuild_count == rebuilds

    def test_a_lattice_jump_forces_a_rebuild(self, system):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            build(), atype, cell, devices=[DEVICE] * 2, skin=2.0, memory_headroom=None
        )
        e0, _ = ev(torch.as_tensor(coord, device=DEVICE))
        rebuilds = ev.rebuild_count
        jumped = np.array(coord, copy=True)
        jumped[0] += cell[0]
        e1, _ = ev(torch.as_tensor(jumped, device=DEVICE))
        assert ev.rebuild_count == rebuilds + 1
        assert e1 == pytest.approx(e0, abs=1e-9)

    def test_one_device_is_image_blind(self, system):
        coord, atype, cell, *_ = system
        ev = DistributedEvaluator(
            build(), atype, cell, devices=[DEVICE], memory_headroom=None
        )
        e0, f0 = ev(torch.as_tensor(coord, device=DEVICE))
        f0 = f0.clone()
        rebuilds = ev.rebuild_count
        e1, f1 = ev(torch.as_tensor(shifted(coord, cell), device=DEVICE))
        assert ev.rebuild_count == rebuilds
        assert e1 == pytest.approx(e0, abs=1e-9)
        np.testing.assert_allclose(f1.cpu().numpy(), f0.cpu().numpy(), atol=1e-9)


class TestBarostatWalk:
    @pytest.mark.parametrize("n", [1, 2, 4])
    def test_a_walk_under_a_changing_cell_matches_fresh_evaluations(self, system, n):
        coord, atype, cell, *_ = system
        model = build()
        ev = DistributedEvaluator(
            model, atype, cell, devices=[DEVICE] * n, compute_virial=True, skin=2.0,
            memory_headroom=None,
        )  # fmt: skip
        rng = np.random.default_rng(4)
        x, h = coord.copy(), cell.copy()
        for _ in range(4):
            strain = np.eye(3) + rng.normal(0, 3e-3, (3, 3))
            strain = 0.5 * (strain + strain.T)
            x, h = x @ strain.T, h @ strain.T
            x = x + rng.normal(0, 0.02, x.shape)
            ev.set_cell(h)
            e, f = ev(x)
            fresh = DistributedEvaluator(
                model, atype, h, devices=[DEVICE] * n, compute_virial=True,
                memory_headroom=None, long_range={"mesh_dimensions": list(ev.long_range_energy.mesh_dimensions)},
            )  # fmt: skip
            e2, f2 = fresh(x)
            assert e == pytest.approx(e2, abs=1e-9)
            np.testing.assert_allclose(f.cpu().numpy(), f2.cpu().numpy(), atol=1e-9)
            np.testing.assert_allclose(ev.virial, fresh.virial, atol=1e-8)


class TestSetup:
    def test_conflicting_charge_keys_are_refused(self):
        from mace_lr.nvalchemi import build_evaluator
        from tests.model_utils import water_box

        atoms = water_box()
        atoms.info.update(charge=1.0, total_charge=-1.0)
        model = build()
        with pytest.raises(ValueError, match="disagree"):
            build_evaluator(model, atoms, memory_headroom=None)
        explicit = build_evaluator(model, atoms, total_charge=2.0, memory_headroom=None)
        assert explicit.total_charge == 2.0

    def test_build_evaluator_from_a_file_and_read_structure(self, system, tmp_path):
        import ase.io

        from mace_lr.nvalchemi import build_evaluator, read_structure

        coord, atype, cell, *_ = system
        model = build()
        path = tmp_path / "m.model"
        torch.save(model, path)
        atoms = atoms_of(
            torch.as_tensor(coord), torch.as_tensor(atype), torch.as_tensor(cell)
        )
        xyz = tmp_path / "s.xyz"
        ase.io.write(xyz, atoms)
        read = read_structure(xyz)
        ev = build_evaluator(str(path), read, memory_headroom=None)
        direct = DistributedEvaluator(
            model, atype, read.get_cell().array, devices=[DEVICE], memory_headroom=None
        )
        e, f = ev(read.get_positions())
        f = f.clone()
        e2, f2 = direct(read.get_positions())  # the file keeps ~8 digits
        assert e == pytest.approx(e2, abs=1e-10)
        np.testing.assert_allclose(f.cpu().numpy(), f2.cpu().numpy(), atol=1e-10)
        read.info["charge"] = 1.0
        assert build_evaluator(model, read, memory_headroom=None).total_charge == 1.0
        bad = read.copy()
        bad.symbols[0] = "Na"
        with pytest.raises(ValueError, match="type map"):
            build_evaluator(model, bad)


CLUSTER_PBC = (False, False, False)


def cluster(n_mol=12, seed=3):
    """The fixture's molecules as a cluster: no periodic axis, no cell, centred
    on the origin as a cluster file would be."""
    atoms = as_cluster(atoms_of(*frame(n_mol=n_mol, box=12.0, seed=seed)), centre=True)
    return atoms, arrays_of(atoms)[1]


class TestCluster:
    """No periodic axis: the direct isolated sum on one device, the neighbour
    list searching its own bounding box, the (zero) cell never read."""

    def test_a_cluster_matches_the_serial_model(self):
        atoms, atype = cluster()
        model = build()
        ref = serial(
            model, atoms.get_positions(), atype, atoms.cell.array, pbc=CLUSTER_PBC
        )
        ev = DistributedEvaluator(
            model, atype, atoms.cell.array, devices=[DEVICE], pbc=CLUSTER_PBC,
            memory_headroom=None,
        )  # fmt: skip
        assert ev.isolated and ev.long_range_energy.method == "isolated"
        e, f = ev(atoms.get_positions())
        assert float(e) == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)
        q = np.asarray(ev.results["charge"])
        assert np.allclose(q, ref["charge"], atol=1e-8) or np.allclose(
            q, -ref["charge"], atol=1e-8
        )
        assert float(ev.results["energy_long_range"]) == pytest.approx(
            ref["energy_long_range"], abs=1e-8
        )

    def test_atoms_may_leave_the_box(self):
        """Nothing is summed over images: an atom far outside the list's
        bounding box of the first search is still a real atom."""
        atoms, atype = cluster()
        model = build()
        ev = DistributedEvaluator(
            model, atype, atoms.cell.array, devices=[DEVICE], pbc=CLUSTER_PBC,
            memory_headroom=None,
        )  # fmt: skip
        ev(atoms.get_positions())  # establish the original neighbour-list box
        far = atoms.get_positions()
        far[:3] += np.array([0.0, 0.0, 35.0])  # a molecule beyond the original box
        ref = serial(model, far, atype, atoms.cell.array, pbc=CLUSTER_PBC)
        e, f = ev(far)
        assert float(e) == pytest.approx(ref["energy"], abs=1e-8)
        np.testing.assert_allclose(f.cpu().numpy(), ref["force"], atol=1e-8)

    def test_several_devices_and_the_virial_are_refused(self):
        atoms, atype = cluster()
        with pytest.raises(ValueError, match="one device"):
            DistributedEvaluator(
                build(), atype, atoms.cell.array, devices=[DEVICE] * 2, pbc=CLUSTER_PBC
            )
        with pytest.raises(ValueError, match="compute_virial"):
            DistributedEvaluator(
                build(), atype, atoms.cell.array, devices=[DEVICE], pbc=CLUSTER_PBC,
                compute_virial=True,
            )  # fmt: skip
        ev = DistributedEvaluator(
            build(), atype, atoms.cell.array, devices=[DEVICE], pbc=CLUSTER_PBC,
            memory_headroom=None,
        )  # fmt: skip
        with pytest.raises(ValueError, match="compute_virial"):
            ev.set_compute_virial(True)

    def test_read_structure_and_build_evaluator_leave_a_cluster_alone(self, tmp_path):
        import ase.io

        from mace_lr.nvalchemi import build_evaluator, read_structure

        atoms, atype = cluster()
        xyz = tmp_path / "cluster.extxyz"
        ase.io.write(xyz, atoms)
        read = read_structure(xyz)
        assert read.pbc.tolist() == [False] * 3
        np.testing.assert_allclose(read.cell.array, 0.0)
        np.testing.assert_allclose(
            read.get_positions(), atoms.get_positions(), atol=1e-6
        )
        model = build()
        ev = build_evaluator(model, read, memory_headroom=None)
        np.testing.assert_allclose(read.cell.array, 0.0)  # not boxed, not moved
        e, _ = ev(read.get_positions())
        ref = serial(
            model, atoms.get_positions(), atype, atoms.cell.array, pbc=CLUSTER_PBC
        )
        assert float(e) == pytest.approx(ref["energy"], abs=1e-6)
        # a dummy cell in the file (packmol, some converters) is carried along unread
        boxed = read.copy()
        boxed.set_cell(np.eye(3) * 30.0)
        e2, _ = build_evaluator(model, boxed, memory_headroom=None)(
            boxed.get_positions()
        )
        assert float(e2) == pytest.approx(float(e), abs=1e-8)
        wire = atoms.copy()
        wire.set_cell(np.eye(3) * 30.0)
        wire.pbc = (True, False, False)
        ase.io.write(tmp_path / "wire.extxyz", wire)
        with pytest.raises(ValueError, match="wire"):
            read_structure(tmp_path / "wire.extxyz")

    @pytest.mark.gpu
    def test_the_periodic_sum_converges_onto_it(self):
        """A cluster in a growing cube: the explicit Ewald sum (minus self term
        and background) converges onto the isolated engine term as 1/L^3."""
        atoms, atype = cluster()
        model = build()
        ev = DistributedEvaluator(
            model, atype, atoms.cell.array, devices=[DEVICE], pbc=CLUSTER_PBC,
            memory_headroom=None,
        )  # fmt: skip
        ev(atoms.get_positions())
        isolated = float(ev.results["energy_long_range"])
        diffs = []
        for length in (80.0, 160.0):
            centred = atoms.get_positions() - atoms.get_positions().mean(0) + length / 2
            periodic = DistributedEvaluator(
                model, atype, np.eye(3) * length, devices=[DEVICE], memory_headroom=None,
                long_range={"method": "ewald", "accuracy": 1e-10},
            )  # fmt: skip
            periodic(centred)
            diffs.append(abs(float(periodic.results["energy_long_range"]) - isolated))
        assert diffs[0] > diffs[1]
        assert diffs[0] / diffs[1] == pytest.approx(8.0, rel=0.15)

"""Born effective charges from the MD engine, per edge (docs/multipoles.md).

The charge part is in ``born_form``: the pair form (B), ``Z_i = q_i I +
½ Σ_{dst(e)=i} r_e ⊗ g_e − ½ Σ_{src(e)=i} r_e ⊗ g_e``, by default since
2026-11-24 (the user's decision), or ``"moment"``, the local ``∂P/∂r``,
``Z_i = q_i I − Σ_{src(e)=i} r_e ⊗ g_e``, with ``g_e = d raw / d r_e`` from
one VJP per partition (exact for a receptive field of one r_max: one MACE
layer, or local blocks for layers 2+; every test runs for both) and the
projection's moment left out along every axis (the user, 2026-11-16). The
acoustic sum rule (``sum_i Z_i = Q I``) is imposed by a mean shift unless
``born_sum_rule=False``: round-off for the pair form.
Pinned: the sum rule, that the raw moment form misses it in a cell and the
raw pair form keeps it; both formulas assembled by hand from a
finite-difference jacobian of the raw charges; the per-atom Jacobian
reference in either form in a box, a charged box, a cluster and a slab;
translation invariance, partitioned = serial, rotation covariance, the field
force, the refusal for deeper models and for an unknown form.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mace_lr.nvalchemi import DistributedEvaluator, evaluate_partitioned, to_numpy
from mace_lr.nvalchemi.born import field_force
from tests.engine_fixture import DEVICE, build, engine_term, frame_np

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def molecules_in_big_box(n_mol=8, region=9.0, box=30.0, seed=2):
    """Molecules in a small region of a big periodic box."""
    coord, atype, _ = frame_np(n_mol=n_mol, box=region, seed=seed)
    return coord + (box - region) / 2, atype, np.eye(3) * box


def born_of(model, coord, atype, cell, n=1, total_charge=0.0, **kw):
    return to_numpy(
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
            compute_born=True, total_charge=total_charge,
            long_range_energy=engine_term(model, cell), **kw,
        )
    )  # fmt: skip


@pytest.fixture(scope="module", params=["one_layer", "local_two_layers"])
def model(request):
    return build() if request.param == "one_layer" else build(layers=2, local=True)


@pytest.mark.parametrize("form", ["pair", "moment"])
@pytest.mark.parametrize("total", [0.0, 1.0])
def test_acoustic_sum_rule(model, total, form):
    """Imposed by default; the raw moment form misses it in a cell, the raw pair
    form keeps it, and the rule is one uniform shift."""
    coord, atype, cell = frame_np(n_mol=16, box=14.0)
    out = born_of(model, coord, atype, cell, total_charge=total, born_form=form)
    np.testing.assert_allclose(out["born_charge"].sum(0), total * np.eye(3), atol=1e-12)
    raw = born_of(
        model,
        coord,
        atype,
        cell,
        total_charge=total,
        born_sum_rule=False,
        born_form=form,
    )
    miss = np.abs(raw["born_charge"].sum(0) - total * np.eye(3)).max()
    assert miss > 1e-6 if form == "moment" else miss < 1e-8
    shift = out["born_charge"] - raw["born_charge"]
    np.testing.assert_allclose(
        shift, np.broadcast_to(shift[0], shift.shape), atol=1e-12
    )


def test_matches_both_forms_assembled_from_finite_differences(model):
    """The one-VJP edge sums equal each formula by hand (deepmd-lr's check).

    Moment: ``Z_i = q_i I + sum_j (r_j - r_i) (x) d raw_j / d r_i``; pair (the
    default): ``Z_i = q_i I + ½ sum_j (r_j - r_i) (x) (d raw_j / d r_i +
    d raw_i / d r_j)``; the jacobian of the raw charges by finite
    differences. In a periodic box the projection's moment is left out, so
    these are the raw tensors. A cluster in a big box keeps every pair on
    one image.
    """
    from tests.engine_fixture import engine_batch

    coord, atype, cell = molecules_in_big_box(n_mol=4, region=7.0)
    out = born_of(model, coord, atype, cell, born_sum_rule=False, born_form="moment")
    fast, q = out["born_charge"], out["charge"]
    pair = born_of(model, coord, atype, cell, born_sum_rule=False)["born_charge"]

    def raw_charges(pos):
        data = engine_batch(pos, atype, cell)
        return model(data, compute_force=False)["charges_raw"].detach().cpu().numpy()

    n, h = len(coord), 1e-5
    jac = np.zeros((n, n, 3))  # jac[i, k] = d raw_i / d r_k
    for k in range(n):
        for b in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[k, b] += h
            minus[k, b] -= h
            jac[:, k, b] = (raw_charges(plus) - raw_charges(minus)) / (2 * h)
    slow = np.zeros((n, 3, 3))
    slow_pair = np.zeros((n, 3, 3))
    for i in range(n):
        slow[i] = q[i] * np.eye(3)
        slow_pair[i] = q[i] * np.eye(3)
        for j in range(n):
            if j != i:
                slow[i] += np.outer(coord[j] - coord[i], jac[j, i])
                slow_pair[i] += 0.5 * np.outer(
                    coord[j] - coord[i], jac[j, i] + jac[i, j]
                )
    assert np.abs(fast - slow).max() < 1e-7, np.abs(fast - slow).max()
    assert np.abs(pair - slow_pair).max() < 1e-7, np.abs(pair - slow_pair).max()
    flow = slow - q[:, None, None] * np.eye(3)
    assert np.abs(flow).max() > 1e-4  # the charges do flow
    assert np.abs(pair - fast).max() > 1e-4  # and the two forms differ


def test_translation_invariance(model):
    coord, atype, cell = molecules_in_big_box()
    a = born_of(model, coord, atype, cell)["born_charge"]
    b = born_of(model, coord + np.array([3.7, -1.2, 0.8]), atype, cell)["born_charge"]
    np.testing.assert_allclose(b, a, atol=1e-10)


@pytest.mark.parametrize("n", [2, 4])
def test_partitioned_equals_serial(model, n):
    args = frame_np(n_mol=16, box=14.0)
    one = born_of(model, *args)["born_charge"]
    many = born_of(model, *args, n=n)["born_charge"]
    np.testing.assert_allclose(many, one, atol=1e-10)


@pytest.mark.parametrize("mode", ["masked", "recompute"])
def test_modes_give_the_same_tensor(model, mode):
    args = frame_np(n_mol=16, box=14.0)
    kw = (
        {"edge_padding": "masked"}
        if mode == "masked"
        else {"response_mode": "recompute"}
    )
    np.testing.assert_allclose(
        born_of(model, *args, n=2, **kw)["born_charge"], born_of(model, *args)["born_charge"],
        atol=1e-10,
    )  # fmt: skip


def test_rotation_covariance(model):
    coord, atype, cell = molecules_in_big_box()
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    centre = cell.diagonal() / 2
    rotated = (coord - centre) @ q.T + centre
    z = born_of(model, coord, atype, cell)["born_charge"]
    zr = born_of(model, rotated, atype, cell)["born_charge"]
    np.testing.assert_allclose(zr, np.einsum("ab,ibc,dc->iad", q, z, q), atol=1e-8)


def test_field_force_and_screening(model):
    c, t, h = frame_np(n_mol=16, box=14.0)
    e = np.array([0.05, -0.02, 0.01])
    plain = DistributedEvaluator(model, t, h, devices=[DEVICE], memory_headroom=None)
    _, f0 = plain(c)
    f0 = f0.clone()
    field = DistributedEvaluator(
        model, t, h, devices=[DEVICE], efield=e, memory_headroom=None
    )
    _, f1 = field(c)
    z = np.asarray(field.results["born_charge"])
    np.testing.assert_allclose(
        f1.cpu().numpy() - f0.cpu().numpy(), np.einsum("iab,a->ib", z, e), atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(field.results["field_force"]).sum(0), 0.0, atol=1e-10
    )
    screened = DistributedEvaluator(
        model,
        t,
        h,
        devices=[DEVICE],
        compute_born=True,
        eps_inf=4.0,
        charge_sign=1.0,  # the driver's raw branch
        memory_headroom=None,
    )
    screened(c)
    np.testing.assert_allclose(
        np.asarray(screened.results["born_charge"]),
        2.0 * born_of(model, c, t, h)["born_charge"],
        atol=1e-12,
    )
    torch.testing.assert_close(
        field_force(torch.as_tensor(z), e),
        torch.as_tensor(np.einsum("iab,a->ib", z, e)),
    )
    with pytest.raises(ValueError, match="virial"):
        DistributedEvaluator(
            model, t, h, devices=[DEVICE], efield=e, compute_virial=True
        )


@pytest.mark.parametrize("form", ["pair", "moment"])
def test_local_engine_born_matches_the_autograd_reference(form):
    """The one-VJP edge assembly against the explicit Jacobian, any depth."""
    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import atoms_of

    local = build(layers=2, local=True)
    coord, atype, cell = molecules_in_big_box(n_mol=4, region=7.0)
    fast = born_of(local, coord, atype, cell, born_sum_rule=False, born_form=form)[
        "born_charge"
    ]
    ref = born_charges_reference(
        local,
        atoms_of(torch.as_tensor(coord), torch.as_tensor(atype), torch.as_tensor(cell)),
        form=form,
        sum_rule=False,
    )
    np.testing.assert_allclose(fast, ref, atol=1e-8)


def test_an_unknown_form_is_refused():
    coord, atype, cell = frame_np(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="born_form"):
        born_of(build(), coord, atype, cell, born_form="berry")
    with pytest.raises(ValueError, match="born_form"):
        DistributedEvaluator(
            build(), atype, cell, devices=[DEVICE], compute_born=True, born_form="dP"
        )


def test_born_is_refused_for_two_stock_layers():
    coord, atype, cell = frame_np(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="one r_max"):
        born_of(build(layers=2), coord, atype, cell)


def test_born_needs_charges():
    coord, atype, cell = frame_np(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="charges"):
        evaluate_partitioned(
            build(long_range=False), coord, atype, cell, compute_born=True
        )


def _flipped(model):
    """The twin on the other sign branch: the charge head's last linear negated."""
    import copy

    twin = copy.deepcopy(model)
    with torch.no_grad():
        for block in twin.charge_readouts:
            last = block.linear_2 if hasattr(block, "linear_2") else block.linear
            for p in last.parameters():
                p.neg_()
    return twin


def test_charge_sign_convention_fixes_the_field_force(model):
    """Both sign branches report the same charges, Born tensors and field force."""
    coord, atype, cell = molecules_in_big_box()
    twin = _flipped(model)
    field = [0.0, 0.0, 0.01]

    def ev_of(m, **kw):
        return DistributedEvaluator(
            m, atype, cell, devices=[DEVICE], memory_headroom=None, efield=field, **kw
        )

    a, b = ev_of(model), ev_of(twin)
    assert a.charge_sign is None  # decided at the first evaluation
    ea, fa = a(coord)
    fa = fa.detach().cpu().numpy().copy()
    eb, fb = b(coord)
    assert a.charge_sign in (1.0, -1.0) and b.charge_sign == -a.charge_sign
    assert ea == pytest.approx(eb, abs=1e-9)
    np.testing.assert_allclose(
        fa, fb.detach().cpu().numpy(), atol=1e-9
    )  # includes the field force
    for key in ("charge", "dE_dq", "born_charge", "field_force"):
        np.testing.assert_allclose(
            a.results[key], b.results[key], atol=1e-9, err_msg=key
        )
    # the convention: oxygen (the more electronegative element) negative on average
    oxygen = atype == list(a.model.get_type_map()).index("O")
    assert a.results["charge"][oxygen].mean() <= 0.0
    # a fixed sign reports that branch as it is
    for sign in (1.0, -1.0):
        fixed = ev_of(twin, charge_sign=sign)
        assert fixed.charge_sign == sign
        fixed(coord)
        np.testing.assert_allclose(
            fixed.results["charge"],
            sign * b.charge_sign * b.results["charge"],
            atol=1e-12,
        )
    for bad in (2, 0, "yes", True):
        with pytest.raises(ValueError, match="charge_sign"):
            ev_of(model, charge_sign=bad)
    # a net charge pins the branch: nothing is flipped, the charges sum to Q
    charged = ev_of(twin, total_charge=1.0)
    charged(coord)
    assert charged.charge_sign == 1.0
    assert charged.results["charge"].sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("form", ["pair", "moment"])
@pytest.mark.parametrize("n", [1, 2])
def test_cluster_born_matches_the_explicit_jacobian(model, n, form):
    """No periodic axis: the engine's raw Born tensors on the isolated sum
    equal the autograd reference's in either form, on one partition and on
    two; the local moment form misses the sum rule as in a cell (the
    projection's moment is left out, the user, 2026-11-16), the pair form
    keeps it; the default shift restores it."""
    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import arrays_of, as_cluster, atoms_of, frame

    atoms = as_cluster(atoms_of(*frame(n_mol=12, box=12.0, seed=3)), centre=True)
    coord, atype, cell = arrays_of(atoms)
    if n > 1:
        # The partitioner splits the atoms in the cell's coordinates, so it
        # needs an invertible cell. With no periodic axis, a box around the
        # cluster changes nothing else.
        cell = np.eye(3) * 40.0
    pbc = (False, False, False)
    engine = to_numpy(
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
            pbc=pbc, compute_born=True, born_sum_rule=False, born_form=form,
            long_range_energy=engine_term(model, cell, pbc),
        )
    )["born_charge"]  # fmt: skip
    reference = born_charges_reference(model, atoms, form=form, sum_rule=False)
    np.testing.assert_allclose(engine, reference, atol=1e-8)
    miss = np.abs(engine.sum(0)).max()
    assert miss > 1e-6 if form == "moment" else miss < 1e-8
    shifted = DistributedEvaluator(
        model, atype, cell, devices=[DEVICE], pbc=(False, False, False),
        memory_headroom=None, compute_born=True, charge_sign=1.0, born_form=form,
    )  # fmt: skip
    shifted(coord)
    np.testing.assert_allclose(
        np.asarray(shifted.results["born_charge"]).sum(0), np.zeros((3, 3)), atol=1e-10
    )


@pytest.mark.parametrize("form", ["pair", "moment"])
@pytest.mark.parametrize("n", [1, 2])
def test_slab_born_matches_the_explicit_jacobian(model, n, form):
    """One open axis: either form along the normal too, as the per-atom
    Jacobian reference takes it, on one partition and on two."""
    import copy

    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import arrays_of, as_slab, atoms_of, frame

    atoms = as_slab(atoms_of(*frame(n_mol=16, box=14.0, seed=3)), vacuum=20.0)
    coord, atype, cell = arrays_of(atoms)
    pbc = (True, True, False)
    engine = to_numpy(
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
            pbc=pbc, compute_born=True, born_sum_rule=False, born_form=form,
            long_range_energy=engine_term(model, cell, pbc),
        )
    )["born_charge"]  # fmt: skip
    # the reference's own forward refuses a slab without its slab term; the
    # charges, all the Born tensor reads, do not depend on it
    slab_model = copy.deepcopy(model)
    slab_model.set_long_range(
        slab_correction=True, slab_open_axis_length=float(cell[2, 2])
    )
    reference = born_charges_reference(slab_model, atoms, form=form, sum_rule=False)
    np.testing.assert_allclose(engine, reference, atol=1e-8)


def test_auto_sign_is_read_off_an_accepted_step(model, monkeypatch):
    """A step whose neighbour list overflowed is redone; the charges of the
    truncated graph must not decide the "auto" sign for the rest of the run."""
    from mace_lr.nvalchemi.nlist import STATUS_EDGE_OVERFLOW

    coord, atype, cell = molecules_in_big_box()
    clean = DistributedEvaluator(
        model, atype, cell, devices=[DEVICE], memory_headroom=None
    )
    clean(coord)
    ev = DistributedEvaluator(
        model, atype, cell, devices=[DEVICE], memory_headroom=None
    )
    calls = {"n": 0}
    evaluate, status = ev._evaluate, ev._device_status

    def first_step_truncated(tracked):
        out = evaluate(tracked)
        calls["n"] += 1
        if calls["n"] == 1:
            out["charge"] = -out["charge"]  # what a truncated graph might give
        return out

    def first_step_overflowed(tracked):
        flags = status(tracked)
        if calls["n"] == 1:
            flags[STATUS_EDGE_OVERFLOW] = 1
        return flags

    monkeypatch.setattr(ev, "_evaluate", first_step_truncated)
    monkeypatch.setattr(ev, "_device_status", first_step_overflowed)
    monkeypatch.setattr(ev, "_grow_lists", lambda: None)
    with pytest.warns(RuntimeWarning, match="widened"):
        ev(coord)
    assert calls["n"] == 2 and ev.charge_sign == clean.charge_sign
    np.testing.assert_allclose(
        ev.results["charge"], clean.results["charge"], atol=1e-12
    )


def _atoms_of(model, coord, atype, cell):
    from ase import Atoms

    type_map = list(model.get_type_map()) if hasattr(model, "get_type_map") else None
    symbols = [type_map[t] for t in atype] if type_map else None
    if symbols is None:
        import ase.data

        symbols = [
            ase.data.chemical_symbols[int(model.atomic_numbers[t])] for t in atype
        ]
    return Atoms(symbols, positions=coord, cell=cell, pbc=True)


@pytest.mark.parametrize("form", ["pair", "moment"])
@pytest.mark.parametrize("n", [1, 2])
def test_engine_born_matches_the_explicit_jacobian(model, n, form):
    """An independent reference: autograd Jacobian of the raw charges, any
    depth, in a charged periodic box on one partition and on two, in either
    form."""
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = molecules_in_big_box()
    engine = born_of(
        model,
        coord,
        atype,
        cell,
        n=n,
        total_charge=1.0,
        born_sum_rule=False,
        born_form=form,
    )["born_charge"]
    atoms = _atoms_of(model, coord, atype, cell)
    atoms.info["total_charge"] = 1.0
    reference = born_charges_reference(model, atoms, form=form, sum_rule=False)
    np.testing.assert_allclose(engine, reference, atol=1e-8)


def test_explicit_jacobian_born_for_two_layers():
    """The reference runs where the engine refuses, and keeps the sum rule."""
    from mace_lr.model.born import born_charges_reference

    two = build(layers=2)
    coord, atype, cell = molecules_in_big_box()  # 30 A box: 2 x r_max = 12 A < 15 A
    atoms = _atoms_of(two, coord, atype, cell)
    born = born_charges_reference(two, atoms)
    assert born.shape == (len(atoms), 3, 3)
    np.testing.assert_allclose(born.sum(0), np.zeros((3, 3)), atol=1e-10)
    small = _atoms_of(two, coord, atype, np.eye(3) * 20.0)  # 2 x 12 A > 20 A
    with pytest.raises(ValueError, match="supercell"):
        born_charges_reference(two, small)


def test_reference_born_chunked_subset_and_validation(model):
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = molecules_in_big_box()
    atoms = _atoms_of(model, coord, atype, cell)
    # raw: the mean shift of a subset is the cell's only for one image of a supercell
    full = born_charges_reference(model, atoms, rows_per_backward=1, sum_rule=False)
    subset = born_charges_reference(
        model, atoms, n_atoms=5, rows_per_backward=4, sum_rule=False
    )
    np.testing.assert_allclose(subset, full[:5], atol=1e-10)
    for invalid in (0, len(atoms) + 1):
        with pytest.raises(ValueError, match="n_atoms"):
            born_charges_reference(model, atoms, n_atoms=invalid)
    with pytest.raises(ValueError, match="rows_per_backward"):
        born_charges_reference(model, atoms, rows_per_backward=0)


def test_reference_born_does_not_retry_unrelated_errors(model, monkeypatch):
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = molecules_in_big_box()
    atoms = _atoms_of(model, coord, atype, cell)
    calls = []

    def fail(*args, **kwargs):
        calls.append(kwargs)
        raise RuntimeError("unrelated backward failure")

    monkeypatch.setattr(torch.autograd, "grad", fail)
    with pytest.raises(RuntimeError, match="unrelated backward failure"):
        born_charges_reference(model, atoms, rows_per_backward=4)
    assert len(calls) == 1


def test_reference_born_retries_one_row_after_out_of_memory(model, monkeypatch):
    """A CUDA OOM in the batched backward falls back to one row per backward."""
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = molecules_in_big_box()
    atoms = _atoms_of(model, coord, atype, cell)
    expected = born_charges_reference(model, atoms, rows_per_backward=1)
    real_grad = torch.autograd.grad
    batched_calls = []

    def grad(*args, **kwargs):
        if kwargs.get("is_grads_batched"):
            batched_calls.append(kwargs)
            raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
        return real_grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", grad)
    born = born_charges_reference(model, atoms, rows_per_backward=4)
    assert len(batched_calls) == 1
    np.testing.assert_allclose(born, expected, rtol=0, atol=1e-12)

"""Born effective charges from the MD engine.

``Z_i = q_i I + 1/2 sum_{e -> i} r_e (x) g_e - 1/2 sum_{e <- i} r_e (x) g_e``
with ``g_e = d raw / d r_e`` from one VJP per partition (exact for a
receptive field of one r_max: one MACE layer, or local blocks for layers 2+;
every test runs for both). Pinned: the acoustic sum rule (``sum_i Z_i = Q I``), the dipole
pair formula assembled by hand from a finite-difference jacobian of the raw
charges (deepmd-lr's check; this Z is by design not the dipole derivative),
translation invariance, partitioned = serial, rotation
covariance, the field force, the CSR kernel against the scatter, and the
refusal for deeper models.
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


@pytest.mark.parametrize("total", [0.0, 1.0])
def test_acoustic_sum_rule(model, total):
    coord, atype, cell = frame_np(n_mol=16, box=14.0)
    out = born_of(model, coord, atype, cell, total_charge=total)
    np.testing.assert_allclose(out["born_charge"].sum(0), total * np.eye(3), atol=1e-12)


def test_matches_a_pairwise_assembly_from_finite_differences(model):
    """deepmd-lr's check: the one-VJP edge sums equal the pair formula by hand.

    ``Z_i = q_i I + 1/2 sum_j (r_ji (x) d raw_i / d r_j - r_ij (x) d raw_j / d r_i)``,
    the jacobian of the raw charges by finite differences. This Z is by
    design not the derivative of ``sum_j q_j r_j`` (deepmd-lr ``born.py``:
    the centroid term is dropped, being undefined under periodic boundaries),
    so the dipole is not the reference. A cluster in a big box keeps every
    pair on one image.
    """
    from tests.engine_fixture import engine_batch

    coord, atype, cell = molecules_in_big_box(n_mol=4, region=7.0)
    out = born_of(model, coord, atype, cell)
    fast, q = out["born_charge"], out["charge"]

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
    for i in range(n):
        slow[i] = q[i] * np.eye(3)
        for j in range(n):
            if j != i:
                r_ji = coord[j] - coord[i]
                slow[i] += 0.5 * (
                    np.outer(r_ji, jac[i, j]) - np.outer(-r_ji, jac[j, i])
                )
    assert np.abs(fast - slow).max() < 1e-7, np.abs(fast - slow).max()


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


def test_local_engine_born_matches_the_autograd_reference():
    """The one-VJP edge assembly against the explicit Jacobian, any depth."""
    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import atoms_of

    local = build(layers=2, local=True)
    coord, atype, cell = molecules_in_big_box(n_mol=4, region=7.0)
    fast = born_of(local, coord, atype, cell)["born_charge"]
    ref = born_charges_reference(
        local,
        atoms_of(torch.as_tensor(coord), torch.as_tensor(atype), torch.as_tensor(cell)),
        form="pair",  # the engine's form
    )
    np.testing.assert_allclose(fast, ref, atol=1e-8)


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


def test_cluster_born_matches_the_explicit_jacobian(model):
    """No periodic axis: the engine's Born tensors on the isolated sum equal
    the autograd reference and keep the sum rule, as the docs promise."""
    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import arrays_of, as_cluster, atoms_of, frame

    atoms = as_cluster(atoms_of(*frame(n_mol=12, box=12.0, seed=3)), centre=True)
    coord, atype, cell = arrays_of(atoms)
    ev = DistributedEvaluator(
        model, atype, cell, devices=[DEVICE], pbc=(False, False, False),
        memory_headroom=None, compute_born=True, charge_sign=1.0,
    )  # fmt: skip
    ev(coord)
    engine = np.asarray(ev.results["born_charge"])
    reference = born_charges_reference(model, atoms, form="pair")  # the engine's form
    np.testing.assert_allclose(engine, reference, atol=1e-8)
    np.testing.assert_allclose(engine.sum(0), np.zeros((3, 3)), atol=1e-10)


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


def test_engine_born_matches_the_explicit_jacobian(model):
    """An independent reference: autograd Jacobian of the raw charges, any depth."""
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = molecules_in_big_box()
    engine = born_of(model, coord, atype, cell, total_charge=1.0)["born_charge"]
    atoms = _atoms_of(model, coord, atype, cell)
    atoms.info["total_charge"] = 1.0
    reference = born_charges_reference(model, atoms, form="pair")  # the engine's form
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

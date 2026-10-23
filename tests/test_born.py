"""Born effective charges from the MD engine.

``Z_i = q_i I + 1/2 sum_{e -> i} r_e (x) g_e - 1/2 sum_{e <- i} r_e (x) g_e``
(``born_observable="pair"``) and the dipole derivative
``Z_i = q_i I - sum_{e <- i} r_e (x) g_e`` (``"flux"``), with ``g_e = d raw /
d r_e`` from one VJP per partition (exact for one MACE layer). Pinned: the
flux tensor against central differences of the dipole, the acoustic sum rule (``sum_i Z_i = Q I``), the dipole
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
from tests.engine_fixture import DEVICE, build, engine_term, frame

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def cluster(n_mol=8, region=9.0, box=30.0, seed=2):
    """Molecules in a small region of a big periodic box."""
    coord, atype, _ = frame(n_mol=n_mol, box=region, seed=seed)
    c = coord[0].cpu().numpy() + (box - region) / 2
    return c, atype[0].cpu().numpy(), np.eye(3) * box


def born_of(model, coord, atype, cell, n=1, total_charge=0.0, **kw):
    return to_numpy(
        evaluate_partitioned(
            model, coord, atype, cell, n_partitions=n, devices=[DEVICE] * n,
            compute_born=True, total_charge=total_charge,
            long_range_energy=engine_term(model, cell), **kw,
        )
    )  # fmt: skip


@pytest.fixture(scope="module")
def model():
    return build()


@pytest.mark.parametrize("total", [0.0, 1.0])
def test_acoustic_sum_rule(model, total):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    out = born_of(
        model,
        coord[0].cpu().numpy(),
        atype[0].cpu().numpy(),
        cell[0].cpu().numpy(),
        total_charge=total,
    )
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
    from mace.tools import AtomicNumberTable

    from tests.engine_fixture import atoms_of
    from tests.model_utils import to_batch

    coord, atype, cell = cluster(n_mol=4, region=7.0)
    out = born_of(model, coord, atype, cell)
    fast, q = out["born_charge"], out["charge"]
    z_table = AtomicNumberTable([1, 8])

    def raw_charges(pos):
        atoms = atoms_of(
            torch.as_tensor(pos), torch.as_tensor(atype), torch.as_tensor(cell)
        )
        data = to_batch([atoms], r_max=6.0, z_table=z_table, device=DEVICE)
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


def test_flux_observable_is_the_dipole_derivative(model):
    """``observable="flux"`` is the derivative of the dipole ``sum_j q_j r_j``.

    On an isolated cluster the dipole is defined, and central differences of
    it equal the ``"exact"`` reference tensor; the engine's flux tensor is the
    same thing without the centroid term, whose per-atom size and acoustic
    residual are pinned too. This also pins which end of a directed edge the
    flux term attributes the response to (the pair form is blind to that).
    """
    from mace.tools import AtomicNumberTable

    from mace_lr.model.born import born_charges_reference
    from tests.engine_fixture import atoms_of
    from tests.model_utils import to_batch

    coord, atype, cell = cluster(n_mol=4, region=7.0)
    out = born_of(model, coord, atype, cell, born_observable="flux")
    engine, q = out["born_charge"], out["charge"]
    atoms = _atoms_of(model, coord, atype, cell)
    flux = born_charges_reference(model, atoms, observable="flux")
    exact = born_charges_reference(model, atoms, observable="exact")
    pair = born_charges_reference(model, atoms, observable="pair")
    np.testing.assert_allclose(engine, flux, atol=1e-8)
    z_table = AtomicNumberTable([1, 8])

    def dipole(pos):
        a = atoms_of(
            torch.as_tensor(pos), torch.as_tensor(atype), torch.as_tensor(cell)
        )
        data = to_batch([a], r_max=6.0, z_table=z_table, device=DEVICE)
        charge = model(data, compute_force=False)["charges"].detach().cpu().numpy()
        return charge @ pos

    n, h = len(coord), 1e-5
    fd = np.zeros((n, 3, 3))
    for i in range(n):
        for b in range(3):
            plus, minus = coord.copy(), coord.copy()
            plus[i, b] += h
            minus[i, b] -= h
            fd[i, :, b] = (dipole(plus) - dipole(minus)) / (2 * h)
    np.testing.assert_allclose(exact, fd, atol=1e-7)
    # The flux tensor differs from the exact derivative by the centroid term
    # alone, which sums to the flux tensor's acoustic residual.
    centroid = exact - flux
    np.testing.assert_allclose(
        flux.sum(0), q.sum() * np.eye(3) - centroid.sum(0), atol=1e-10
    )
    np.testing.assert_allclose(exact.sum(0), q.sum() * np.eye(3), atol=1e-10)
    # And the pair form is a different tensor: the discarded half is not zero.
    assert np.abs(pair - flux).max() > 1e-3


def test_engine_born_observable_is_validated(model):
    coord, atype, cell = cluster()
    with pytest.raises(ValueError, match="born_observable"):
        born_of(model, coord, atype, cell, born_observable="dipole")


def test_translation_invariance(model):
    coord, atype, cell = cluster()
    a = born_of(model, coord, atype, cell)["born_charge"]
    b = born_of(model, coord + np.array([3.7, -1.2, 0.8]), atype, cell)["born_charge"]
    np.testing.assert_allclose(b, a, atol=1e-10)


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("observable", ["pair", "flux"])
def test_partitioned_equals_serial(model, n, observable):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    args = (coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy())
    one = born_of(model, *args, born_observable=observable)["born_charge"]
    many = born_of(model, *args, n=n, born_observable=observable)["born_charge"]
    np.testing.assert_allclose(many, one, atol=1e-10)


@pytest.mark.parametrize("mode", ["masked", "recompute"])
def test_modes_give_the_same_tensor(model, mode):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    args = (coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy())
    kw = (
        {"edge_padding": "masked"}
        if mode == "masked"
        else {"response_mode": "recompute"}
    )
    np.testing.assert_allclose(
        born_of(model, *args, n=2, **kw)["born_charge"], born_of(model, *args)["born_charge"],
        atol=1e-10,
    )  # fmt: skip


@pytest.mark.parametrize("observable", ["pair", "flux"])
def test_rotation_covariance(model, observable):
    coord, atype, cell = cluster()
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    centre = cell.diagonal() / 2
    rotated = (coord - centre) @ q.T + centre
    z = born_of(model, coord, atype, cell, born_observable=observable)["born_charge"]
    zr = born_of(model, rotated, atype, cell, born_observable=observable)["born_charge"]
    np.testing.assert_allclose(zr, np.einsum("ab,ibc,dc->iad", q, z, q), atol=1e-8)


def test_field_force_and_screening(model):
    coord, atype, cell = frame(n_mol=16, box=14.0)
    c, t, h = coord[0].cpu().numpy(), atype[0].cpu().numpy(), cell[0].cpu().numpy()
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
        field_force(torch.as_tensor(z)[None], e)[0],
        torch.as_tensor(np.einsum("iab,a->ib", z, e)),
    )
    with pytest.raises(ValueError, match="virial"):
        DistributedEvaluator(
            model, t, h, devices=[DEVICE], efield=e, compute_virial=True
        )


def test_born_is_refused_for_two_layers():
    coord, atype, cell = frame(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="one-layer"):
        born_of(
            build(layers=2),
            coord[0].cpu().numpy(),
            atype[0].cpu().numpy(),
            cell[0].cpu().numpy(),
        )


def test_born_needs_charges():
    coord, atype, cell = frame(n_mol=4, box=10.0)
    with pytest.raises(ValueError, match="charges"):
        evaluate_partitioned(
            build(long_range=False), coord[0].cpu().numpy(), atype[0].cpu().numpy(),
            cell[0].cpu().numpy(), compute_born=True,
        )  # fmt: skip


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
    coord, atype, cell = cluster()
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

    coord, atype, cell = cluster()
    engine = born_of(model, coord, atype, cell, total_charge=1.0)["born_charge"]
    atoms = _atoms_of(model, coord, atype, cell)
    atoms.info["total_charge"] = 1.0
    reference = born_charges_reference(model, atoms)
    np.testing.assert_allclose(engine, reference, atol=1e-8)


def test_explicit_jacobian_born_for_two_layers():
    """The reference runs where the engine refuses, and keeps the sum rule."""
    from mace_lr.model.born import born_charges_reference

    two = build(layers=2)
    coord, atype, cell = cluster()  # 30 A box: 2 x r_max = 12 A < 15 A
    atoms = _atoms_of(two, coord, atype, cell)
    born = born_charges_reference(two, atoms)
    assert born.shape == (len(atoms), 3, 3)
    np.testing.assert_allclose(born.sum(0), np.zeros((3, 3)), atol=1e-10)
    exact = born_charges_reference(two, atoms, observable="exact")
    np.testing.assert_allclose(exact.sum(0), np.zeros((3, 3)), atol=1e-10)
    flux = born_charges_reference(two, atoms, observable="flux")
    assert flux.shape == (len(atoms), 3, 3) and np.isfinite(flux).all()
    with pytest.raises(ValueError, match="observable"):
        born_charges_reference(two, atoms, observable="dipole")
    small = _atoms_of(two, coord, atype, np.eye(3) * 20.0)  # 2 x 12 A > 20 A
    with pytest.raises(ValueError, match="supercell"):
        born_charges_reference(two, small)


def test_reference_born_chunked_subset_and_validation(model):
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = cluster()
    atoms = _atoms_of(model, coord, atype, cell)
    full = born_charges_reference(model, atoms, rows_per_backward=1)
    subset = born_charges_reference(model, atoms, n_atoms=5, rows_per_backward=4)
    np.testing.assert_allclose(subset, full[:5], atol=1e-10)
    for invalid in (0, len(atoms) + 1):
        with pytest.raises(ValueError, match="n_atoms"):
            born_charges_reference(model, atoms, n_atoms=invalid)
    with pytest.raises(ValueError, match="rows_per_backward"):
        born_charges_reference(model, atoms, rows_per_backward=0)


def test_reference_born_does_not_retry_unrelated_errors(model, monkeypatch):
    from mace_lr.model.born import born_charges_reference

    coord, atype, cell = cluster()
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

    coord, atype, cell = cluster()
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

"""Born charges, ε_e and the calculator outputs of multipole models (docs/multipoles.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mace_lr.ase import LongRangeCalculator
from mace_lr.io import data_loader
from mace_lr.lr.induced import dielectric_scaling
from mace_lr.model.born import born_charges_multipole
from mace_lr.units import COULOMB_CONSTANT_EV_A as KE
from tests.model_utils import rocksalt_slab, water_box, water_cluster
from tests.test_multipole_model import multipole_lr, multipole_model


@pytest.fixture(scope="module")
def model():
    # one layer: a receptive field of r_max, so a 9 A box has one image per pair
    return multipole_model(num_interactions=1).eval()


def outputs(model, atoms):
    batch = next(iter(data_loader(model, [atoms], batch_size=1)))
    data = {
        k: v.to(torch.float64) if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.to_dict().items()
    }
    return model(data, training=False, compute_force=False)


def finite_difference(model, atoms, quantity, h=1e-5, atoms_index=None):
    """``(N, *shape, 3)``: ∂ quantity(model outputs) / ∂ r_i by central differences
    (only the atoms ``atoms_index``, if given)."""
    rows = []
    for i in range(len(atoms)) if atoms_index is None else atoms_index:
        cols = []
        for b in range(3):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[i, b] += h
            minus.positions[i, b] -= h
            up = quantity(outputs(model, plus), plus)
            down = quantity(outputs(model, minus), minus)
            cols.append((up - down) / (2 * h))
        rows.append(torch.stack(cols, dim=-1))
    return torch.stack(rows).detach()


def moment(out, atoms):
    return (out["dipoles"] + out["induced_dipoles"]).sum(0)


def raw_total(out, atoms):
    return out["charges_raw"].sum()


def projection_moment(model, atoms, atoms_index=None):
    """``(r_i − r̄) ⊗ ∇_i Q̃`` ``(N, 3, 3)`` (only the atoms ``atoms_index``, if
    given): what the exact derivative of ``Σ_j q_j r_j`` adds to the local
    form, which leaves it out along every axis (the user, 2026-11-16);
    ``∇_i Q̃`` by central differences."""
    grad = finite_difference(model, atoms, raw_total, atoms_index=atoms_index)
    rows = slice(None) if atoms_index is None else list(atoms_index)
    centred = (atoms.positions - atoms.positions.mean(0))[rows]
    return np.einsum("ia,ib->iab", centred, grad.numpy())


@pytest.mark.parametrize(
    "atoms",
    [water_cluster(3, seed=1), water_box(4, box=9.0, seed=0)],
    ids=["cluster", "box"],
)
def test_dipole_born_charges_match_finite_differences(model, atoms):
    z = born_charges_multipole(model, atoms)
    numeric = finite_difference(model, atoms, moment).numpy()
    assert np.abs(numeric).max() > 1e-4
    assert np.abs(z["Z_u"] - numeric).max() < 1e-7


def test_induced_charge_born_charges_of_a_molecule_match_the_moment(model):
    atoms = water_cluster(3, seed=1)
    z = born_charges_multipole(model, atoms)

    def charge_moment(out, atoms):
        pos = torch.as_tensor(atoms.positions, dtype=torch.float64)
        return (out["induced_charges"][:, None] * pos).sum(0)

    numeric = finite_difference(model, atoms, charge_moment).numpy()
    assert np.abs(numeric).max() > 1e-4
    assert np.abs(z["Z_dq"] - numeric).max() < 1e-7


def test_induced_charge_born_charges_of_a_cell_match_the_phase_form(model):
    """Periodic: the dephased derivative of the Berry phase at the smallest k (raw, no sum rule)."""
    atoms = water_box(4, box=9.0, seed=0)
    z = born_charges_multipole(model, atoms, sum_rule=False)
    cell = np.asarray(atoms.cell.array)
    inv = np.linalg.inv(cell)
    theta0 = 2 * math.pi * (atoms.positions @ inv)  # (N, 3)

    def structure(out, atoms):
        theta = 2 * math.pi * torch.as_tensor(atoms.positions @ inv)
        dq = out["induced_charges"][:, None]
        return torch.stack(
            [(dq * torch.cos(theta)).sum(0), (dq * torch.sin(theta)).sum(0)]
        )

    d = finite_difference(model, atoms, structure).numpy()  # (N, 2, 3 axes, 3 b)
    jac = (
        d[:, 1] * np.cos(theta0)[:, :, None] - d[:, 0] * np.sin(theta0)[:, :, None]
    ) / (2 * math.pi)
    numeric = np.einsum("kc,ikb->icb", cell, jac)
    assert np.abs(z["Z_dq"] - numeric).max() < 1e-7


@pytest.mark.parametrize("charge", [0.0, 1.0])
def test_the_sum_rule_holds_for_a_molecule(model, charge):
    atoms = water_cluster(3, seed=1, total_charge=charge)
    z = born_charges_multipole(model, atoms)
    assert np.abs(z["Z"].sum(0) - charge * np.eye(3)).max() < 1e-10
    assert np.abs(z["Z_u"].sum(0)).max() < 1e-10
    assert np.abs(z["Z_dq"].sum(0)).max() < 1e-10


def test_dielectric_scaling_by_hand():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(5, 3, 3, generator=g, dtype=torch.float64)
    alpha = a @ a.transpose(-1, -2) * 0.01
    batch = torch.tensor([0, 0, 0, 1, 1])
    volume = torch.tensor([200.0, 1.0], dtype=torch.float64)
    periodic = torch.tensor([True, False])
    chi, eps_e = dielectric_scaling(alpha, batch, volume, 1.78, periodic)
    trace = alpha.diagonal(dim1=-2, dim2=-1).sum(-1)[:3].sum() / 3
    eps0 = 1.0 / (4 * math.pi * KE)
    assert torch.allclose(chi[0], trace / (eps0 * 200.0))
    assert torch.allclose(
        eps_e, torch.stack([1.78 / (1 + chi[0]), torch.ones(())]).to(eps_e)
    )
    assert float(chi[1]) == 0.0


def test_calculator_reports_the_multipoles_and_the_physical_polarizability(model):
    atoms = water_box(4, box=9.0, seed=0)
    calc = LongRangeCalculator(
        models=[model], device="cpu", default_dtype="float64", eps_inf=1.78
    )
    atoms.calc = calc
    atoms.get_potential_energy()
    res = calc.results
    n = len(atoms)
    assert res["dipoles"].shape == (n, 3) and res["atomic_polarizability"].shape == (
        n,
        3,
        3,
    )
    assert res["induced_charges"].shape == (n,) and res["field"].shape == (n, 3)
    alpha = res["atomic_polarizability"]
    trace = np.trace(alpha, axis1=1, axis2=2).sum() / 3
    chi = 4 * math.pi * KE * trace / atoms.get_volume()
    assert res["chi"] == pytest.approx(chi, rel=1e-12)
    assert res["eps_e"] == pytest.approx(1.78 / (1 + chi), rel=1e-12)
    expected = res["eps_e"] * KE * alpha.sum(0)
    assert np.allclose(res["polarizability"], expected, rtol=1e-12)


def test_eps_inf_leaves_a_model_with_a_polarizability_latent(model):
    """``eps_inf`` multiplies a charge-only model's charges by ``sqrt(eps_inf)``;
    a model with a polarizability keeps its charges latent, like its other
    per-atom outputs, and reports its factor as ``eps_e``."""
    atoms = water_box(4, box=9.0, seed=0)
    results = {}
    for eps_inf in (None, 1.78):
        a = atoms.copy()
        a.calc = LongRangeCalculator(
            models=[model], device="cpu", default_dtype="float64", eps_inf=eps_inf
        )
        a.get_potential_energy()
        results[eps_inf] = a.calc.results
    plain, given = results[None], results[1.78]
    for key in ("charges", "charges_raw", "dipoles", "induced_dipoles", "energy"):
        np.testing.assert_allclose(given[key], plain[key], rtol=1e-12, atol=1e-12)
    assert "eps_e" in given and "eps_e" not in plain


def _eval_args(tmp_path, model, eps_inf):
    """``mace_lr_eval_configs`` arguments for ``model`` on one water box."""
    import argparse

    import ase.io

    path = tmp_path / "model.model"
    torch.save(model, path)
    ase.io.write(tmp_path / "frames.xyz", [water_box(4, box=9.0, seed=0)])
    return argparse.Namespace(
        configs=str(tmp_path / "frames.xyz"),
        model=str(path),
        output=str(tmp_path / f"out_{eps_inf}.xyz"),
        device="cpu",
        default_dtype="float64",
        batch_size=4,
        compute_stress=False,
        return_node_energies=False,
        info_prefix="MACE_",
        head=None,
        total_charge_key="total_charge",
        charges_key="REF_charges",
        long_range=None,
        eps_inf=eps_inf,
    )


def test_eps_inf_scales_a_model_without_a_polarizability(tmp_path):
    """Without a polarizability ``chi = 0`` and ``eps_e = eps_inf``: the
    charges, dipoles, induced charges and polarization are reported times
    ``sqrt(eps_inf)``, as a charge-only model's charges are; κ, Φ, E and the
    energy are not touched. The same in the calculator and the CLI."""
    from mace_lr.cli import eval_configs

    no_alpha = multipole_model(multipole_lr(alpha=None), num_interactions=1).eval()
    atoms = water_box(4, box=9.0, seed=0)
    results = {}
    for eps_inf in (None, 1.78):
        a = atoms.copy()
        a.calc = LongRangeCalculator(
            models=[no_alpha], device="cpu", default_dtype="float64", eps_inf=eps_inf
        )
        a.get_potential_energy()
        results[eps_inf] = a.calc.results
    plain, given = results[None], results[1.78]
    root = math.sqrt(1.78)
    for key in ("charges", "charges_raw", "dipoles", "induced_charges", "polarization"):
        np.testing.assert_allclose(
            given[key], root * plain[key], rtol=1e-12, atol=1e-12
        )
    for key in ("kappa", "potential", "field", "energy", "forces"):
        np.testing.assert_allclose(given[key], plain[key], rtol=1e-12, atol=1e-12)
    assert "eps_e" not in given and "polarizability" not in given

    written = {
        eps_inf: eval_configs.run(_eval_args(tmp_path, no_alpha, eps_inf))[0]
        for eps_inf in (None, 1.78)
    }
    for key in ("MACE_charges", "MACE_dipoles", "MACE_induced_charges"):
        np.testing.assert_allclose(
            written[1.78].arrays[key], root * written[None].arrays[key], rtol=1e-6
        )
    np.testing.assert_allclose(
        written[1.78].arrays["MACE_kappa"], written[None].arrays["MACE_kappa"]
    )


def test_cheng_form_born_charges_are_reported_too():
    model = multipole_model(multipole_lr(neutral=False), num_interactions=1).eval()
    z = born_charges_multipole(model, water_cluster(3, seed=1))
    assert set(z) == {"Z_q", "Z_q_pair", "Z_q_moment", "Z_dq", "Z_u", "Z", "Z_les"}
    assert all(np.isfinite(v).all() for v in z.values())


def test_eval_configs_writes_the_multipoles(tmp_path, model):
    import argparse

    import ase.io

    from mace_lr.cli import eval_configs

    path = tmp_path / "multipole.model"
    torch.save(model, path)
    frames = [water_box(4, box=9.0, seed=0), water_cluster(3, seed=1)]
    ase.io.write(tmp_path / "frames.xyz", frames)
    out = tmp_path / "out.xyz"
    args = argparse.Namespace(
        configs=str(tmp_path / "frames.xyz"),
        model=str(path),
        output=str(out),
        device="cpu",
        default_dtype="float64",
        batch_size=4,
        compute_stress=False,
        return_node_energies=False,
        info_prefix="MACE_",
        head=None,
        total_charge_key="total_charge",
        charges_key="REF_charges",
        long_range=None,
        eps_inf=1.78,
    )
    eval_configs.run(args)
    written = ase.io.read(out, index=":")
    for atoms in written:
        n = len(atoms)
        assert atoms.arrays["MACE_dipoles"].shape == (n, 3)
        assert atoms.arrays["MACE_atomic_polarizability"].shape == (n, 9)
        assert atoms.arrays["MACE_induced_charges"].shape == (n,)
        assert abs(atoms.arrays["MACE_induced_charges"].sum()) < 1e-7  # text precision
        assert np.asarray(atoms.info["MACE_polarizability"]).shape == (9,)
    assert written[1].info["MACE_eps_e"] == 1.0  # a molecule: no medium


def test_polarization_is_the_total_moment_and_origin_free(model):
    cluster = water_cluster(3, seed=1)
    out = outputs(model, cluster)
    pos = torch.as_tensor(cluster.positions, dtype=torch.float64)
    q = out["charges"] + out["induced_charges"]
    expected = (q[:, None] * pos).sum(0) + (
        out["dipoles"] + out["induced_dipoles"]
    ).sum(0)
    assert torch.allclose(out["polarization"][0], expected, atol=1e-12)
    moved = cluster.copy()
    moved.positions += np.array([3.0, -1.0, 2.5])
    assert torch.allclose(
        outputs(model, moved)["polarization"], out["polarization"], atol=1e-10
    )
    box = water_box(4, box=9.0, seed=0)
    out = outputs(model, box)
    dipole_only = (out["dipoles"] + out["induced_dipoles"]).sum(0)
    assert torch.allclose(out["polarization"][0], dipole_only, atol=1e-12)


def test_charge_born_charges_of_a_molecule_are_the_local_moment_derivative(model):
    """Raw ``Z_q`` is ``∂(Σ_j q_j r_j)/∂r_i`` less the projection's moment
    ``(r_i − r̄) ⊗ ∇_i Q̃``, both by central differences (the user's decision of
    2026-11-16), and so is the raw ``Z`` with ``∂P/∂r``; the pair form is
    neither."""
    atoms = water_cluster(3, seed=1)
    z = born_charges_multipole(model, atoms, sum_rule=False, form="moment")
    dropped = projection_moment(model, atoms)

    def charge_moment(out, atoms):
        pos = torch.as_tensor(atoms.positions, dtype=torch.float64)
        return (out["charges"][:, None] * pos).sum(0)

    def total_moment(out, atoms):
        pos = torch.as_tensor(atoms.positions, dtype=torch.float64)
        q = out["charges"] + out["induced_charges"]
        return (q[:, None] * pos).sum(0) + moment(out, atoms)

    numeric = finite_difference(model, atoms, charge_moment).numpy()
    flow = numeric - np.einsum(
        "i,ab->iab", outputs(model, atoms)["charges"].detach().numpy(), np.eye(3)
    )
    assert np.abs(flow).max() > 1e-3  # the charges do flow
    assert np.abs(dropped).max() > 1e-4  # and the left-out term is not zero
    assert np.abs(z["Z_q"] - (numeric - dropped)).max() < 1e-7
    assert np.abs(z["Z_q_pair"] - numeric).max() > 1e-3
    numeric = finite_difference(model, atoms, total_moment).numpy()
    assert np.abs(z["Z"] - (numeric - dropped)).max() < 1e-7


@pytest.mark.parametrize("charge", [0.0, 1.0])
@pytest.mark.parametrize("case", ["molecule", "slab"])
def test_the_local_form_misses_the_sum_rule_by_the_strain_response_off_bulk_too(
    model, slab_model, case, charge
):
    """``Σ_i Z_q,i = Q I − (∂Q̃/∂ε)ᵀ`` for a molecule and a slab as in a cell, now
    that open axes leave the projection's moment out too (the user,
    2026-11-16); the mean shift restores ``Σ_i Z_q,i = Q I``."""
    from mace_lr.model.born import born_charges_reference

    use, atoms = {
        "molecule": (model, water_cluster(3, seed=1)),
        "slab": (slab_model, rocksalt_slab(reps=3)),
    }[case]
    atoms.info["total_charge"] = charge

    def raw_total_of(strain):
        moved = atoms.copy()
        moved.positions = atoms.positions @ (np.eye(3) + strain).T
        moved.set_cell(atoms.cell.array @ (np.eye(3) + strain).T)
        return float(outputs(use, moved)["charges_raw"].sum())

    h, response = 1e-5, np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            step = np.zeros((3, 3))
            step[a, b] = h
            response[a, b] = (raw_total_of(step) - raw_total_of(-step)) / (2 * h)
    raw = born_charges_reference(use, atoms, form="moment", sum_rule=False)
    miss = raw.sum(0) - charge * np.eye(3)
    assert np.abs(miss).max() > 1e-6
    assert np.abs(miss + response.T).max() < 1e-7
    z = born_charges_reference(use, atoms, form="moment")
    assert np.abs(z.sum(0) - charge * np.eye(3)).max() < 1e-10


def test_charge_born_charges_in_bulk_are_local(model):
    """In a cell the moment form keeps only the local flow: a supercell's first
    image agrees, with the mean shift taken over that image."""
    from mace_lr.model.born import born_charges_reference

    atoms = water_box(4, box=9.0, seed=0)
    small = born_charges_reference(model, atoms, form="moment")
    big = born_charges_reference(
        model, atoms.repeat((2, 1, 1)), form="moment", n_atoms=len(atoms)
    )
    assert (
        np.abs(
            small
            - np.einsum(
                "i,ab->iab",
                outputs(model, atoms)["charges"].detach().numpy(),
                np.eye(3),
            )
        ).max()
        > 1e-3
    )
    assert np.abs(big - small).max() < 1e-9
    with pytest.raises(ValueError, match="form must be one of"):
        born_charges_reference(model, atoms, form="berry")


def test_the_bulk_moment_form_misses_the_sum_rule_by_the_strain_response(model):
    """In a cell ``Σ_i Z_q,i = Q I − (∂Q̃/∂ε)ᵀ`` (PR #11): the raw total charge's
    response to a uniform strain, the same per atom in a 2×2×2 supercell. The
    reference's mean shift (the default) restores ``Q I``."""
    from mace_lr.model.born import born_charges_reference

    atoms = water_box(4, box=9.0, seed=0)

    def raw_total(strain):
        strained = atoms.copy()
        strained.set_cell(atoms.cell.array @ (np.eye(3) + strain).T, scale_atoms=True)
        return float(outputs(model, strained)["charges_raw"].sum())

    h, response = 1e-5, np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            step = np.zeros((3, 3))
            step[a, b] = h
            response[a, b] = (raw_total(step) - raw_total(-step)) / (2 * h)
    raw = born_charges_reference(model, atoms, form="moment", sum_rule=False)
    miss = raw.sum(0)  # Q = 0
    assert np.abs(miss).max() > 1e-3
    assert np.abs(miss + response.T).max() < 1e-7
    big = born_charges_reference(model, atoms.repeat(2), form="moment", sum_rule=False)
    assert np.abs(big.sum(0) / len(big) - miss / len(atoms)).max() < 1e-12
    z = born_charges_reference(model, atoms, form="moment")
    assert np.abs(z.sum(0)).max() < 1e-10
    shift = z - raw
    assert np.abs(shift - shift[0]).max() < 1e-12


@pytest.fixture(scope="module")
def slab_model():
    return multipole_model(multipole_lr(slab=True), num_interactions=1).eval()


def straddling_slab():
    """A rocksalt slab moved across the open axis's boundary, z mod 30 A."""
    atoms = rocksalt_slab(reps=3)
    atoms.positions[:, 2] = np.mod(atoms.positions[:, 2] - 5.7, 30.0)
    return atoms


def unwrap_shift(model, atoms):
    """The constant shifts the slab term applies, (N, 3)."""
    pos = torch.as_tensor(atoms.positions, dtype=torch.float64)
    cell = torch.as_tensor(np.asarray(atoms.cell.array), dtype=torch.float64)
    unwrapped, _ = model.long_range_energy.unwrap_slabs(
        pos,
        cell[None],
        torch.tensor([[True, True, False]]),
        torch.zeros(len(atoms), dtype=torch.long),
    )
    return (unwrapped - pos).numpy()


@pytest.mark.parametrize("wrapped", [False, True], ids=["contiguous", "straddling"])
def test_slab_born_charges_and_polarization_use_the_unwrapped_normal(
    slab_model, wrapped
):
    """With the slab unwrapped as the slab term unwraps it, the normal row of
    raw Z_dq and Z_les is ∂(Σ q z)/∂r, that of raw Z_q the same less the
    projection's moment (z_i − z̄) ∇_i Q̃ (the user, 2026-11-16), and P_z
    carries Σ (q + Δq) z."""
    atoms = straddling_slab() if wrapped else rocksalt_slab(reps=3)
    shift = unwrap_shift(slab_model, atoms)
    assert (np.abs(shift).max() > 1.0) == wrapped
    z_unwrapped = torch.as_tensor(atoms.positions[:, 2] + shift[:, 2])
    out = outputs(slab_model, atoms)
    total_q = out["charges"] + out["induced_charges"]
    p = out["polarization"][0]
    dipoles = (out["dipoles"] + out["induced_dipoles"]).sum(0)
    assert torch.allclose(p[:2], dipoles[:2], atol=1e-12)
    assert torch.allclose(p[2], (total_q * z_unwrapped).sum() + dipoles[2], atol=1e-10)

    def normal_moments(out, moved):
        z = torch.as_tensor(moved.positions[:, 2] + shift[:, 2])
        return torch.stack(
            [
                (out["charges"] * z).sum(),
                (out["induced_charges"] * z).sum(),
                (
                    (
                        out["charges"]
                        + out["induced_charges"]
                        - (out["charges"] + out["induced_charges"]).mean()
                    )
                    * z
                ).sum(),
                out["charges_raw"].sum(),
            ]
        )

    picked = [0, 1, 5, 17, 40, 71]
    numeric = finite_difference(
        slab_model, atoms, normal_moments, atoms_index=picked
    ).numpy()
    z = born_charges_multipole(slab_model, atoms, sum_rule=False, form="moment")
    z_all = atoms.positions[:, 2] + shift[:, 2]
    dropped = (z_all[picked] - z_all.mean())[:, None] * numeric[:, 3]
    assert np.abs(numeric[:, 1]).max() > 1e-4
    assert np.abs(dropped).max() > 1e-5
    assert np.abs(z["Z_q"][picked, 2] - (numeric[:, 0] - dropped)).max() < 1e-7
    assert np.abs(z["Z_dq"][picked, 2] - numeric[:, 1]).max() < 1e-7
    assert np.abs((z["Z_les"] - z["Z_u"])[picked, 2] - numeric[:, 2]).max() < 1e-7


def test_an_interior_atom_s_slab_born_charge_does_not_depend_on_the_thickness(
    slab_model,
):
    """The local form: an atom whose raw charges' neighbourhood (two ``r_max``)
    is the same in a slab of 8 layers and in one of 10 has the same raw Born
    charge, up to its projected charge's ``q I``. The projection's moment the
    exact derivative would add, ``(z_i − z̄) ∇_i Q̃``, moves with the slab's mean
    height (hopper job 713771); the user's decision of 2026-11-16 leaves it out."""
    from mace_lr.model.born import born_charges_reference

    # reps 3: an 8.4 A cell, above twice r_max as the Born functions require.
    # 10 layers: 12.6 A, 42 % of the model's 30 A open axis (a slab must fill
    # less than half; 16 layers filled 70 %, job 719690). The mean height
    # still moves by 1.4 A from the 8-layer slab.
    thick = rocksalt_slab(reps=3, layers=10, rattle=0.02)
    thin = thick[np.rint((thick.positions[:, 2] - 5.0) / 1.4) < 8]
    z = {}
    for name, atoms in (("thin", thin), ("thick", thick)):
        # layer 3: its neighbours (r_max 4 A, up to two layers of 1.4 A away)
        # and theirs lie in layers 0-7 of both slabs, layer 8 being 4.2 A above
        # layer 5. Its atoms have other indices in the two slabs (the builder
        # stacks each column's layers, job 719696), in the same order.
        layer = np.rint((atoms.positions[:, 2] - 5.0) / 1.4).astype(int)
        picked = np.flatnonzero(layer == 3)
        assert len(picked) == 36
        born = born_charges_reference(
            slab_model, atoms, form="moment", method="edges", sum_rule=False
        )
        q = outputs(slab_model, atoms)["charges"].detach().numpy()
        flow = born - np.einsum("i,ab->iab", q, np.eye(3))
        dropped = projection_moment(slab_model, atoms, atoms_index=picked[:4])
        z[name] = (flow[picked], dropped)
    assert np.abs(z["thin"][0]).max() > 1e-4
    assert np.abs(z["thin"][0] - z["thick"][0]).max() < 1e-10
    assert np.abs(z["thin"][1][:, 2] - z["thick"][1][:, 2]).max() > 1e-4


@pytest.mark.parametrize("form", ["moment", "pair"])
@pytest.mark.parametrize("case", ["cluster", "box", "slab", "straddling slab"])
def test_edge_assembly_equals_the_jacobian(model, slab_model, form, case):
    """One backward over the edges gives the per-atom Jacobian's tensors (one layer)."""
    from mace_lr.model.born import born_charges_reference

    use, atoms = {
        "cluster": (model, water_cluster(3, seed=1)),
        "box": (model, water_box(4, box=9.0, seed=0)),
        "slab": (slab_model, rocksalt_slab(reps=3)),
        "straddling slab": (slab_model, straddling_slab()),
    }[case]
    edges = born_charges_reference(use, atoms, form=form, method="edges")
    jacobian = born_charges_reference(use, atoms, form=form, method="jacobian")
    assert (
        np.abs(
            jacobian
            - np.einsum(
                "i,ab->iab", np.trace(jacobian, axis1=1, axis2=2) / 3, np.eye(3)
            )
        ).max()
        > 1e-4
    )
    assert np.abs(edges - jacobian).max() < 1e-10


def test_multipole_born_charges_take_the_edges_by_default(model):
    atoms = water_box(4, box=9.0, seed=0)
    auto = born_charges_multipole(model, atoms)
    jacobian = born_charges_multipole(model, atoms, method="jacobian")
    for key in auto:
        assert np.abs(auto[key] - jacobian[key]).max() < 1e-10, key


@pytest.mark.parametrize("charge", [0.0, 1.0])
def test_the_sum_rule_is_imposed_in_a_cell(model, charge):
    """The bulk moment form misses the projection's moment; the mean removal restores Σ Z = Q I."""
    atoms = water_box(4, box=9.0, seed=0)
    atoms.info["total_charge"] = charge
    raw = born_charges_multipole(model, atoms, sum_rule=False, form="moment")
    z = born_charges_multipole(model, atoms, form="moment")
    assert np.abs(raw["Z_q"].sum(0) - charge * np.eye(3)).max() > 1e-6
    assert np.abs(raw["Z_q_pair"].sum(0) - charge * np.eye(3)).max() < 1e-10
    assert np.abs(z["Z_q"].sum(0) - charge * np.eye(3)).max() < 1e-10
    assert np.abs(z["Z_dq"].sum(0)).max() < 1e-10
    assert np.abs(z["Z_u"].sum(0)).max() < 1e-10
    assert np.abs(z["Z"].sum(0) - charge * np.eye(3)).max() < 1e-10
    # one uniform shift per part, no other change
    shift = z["Z_q"] - raw["Z_q"]
    assert np.abs(shift - shift[0]).max() < 1e-12
    assert np.abs(z["Z_q_pair"] - raw["Z_q_pair"]).max() == 0


def induced_moment(out, atoms):
    return (out["induced_charges"][:, None] * torch.as_tensor(atoms.positions)).sum(0)


def test_the_sum_rule_keeps_an_unconstrained_induced_charge():
    """Cheng's Δq is not neutral: Σ Z_dq is (Σ Δq) I on a molecule, and the rule leaves Z_dq exact."""
    model = multipole_model(multipole_lr(neutral=False), num_interactions=1).eval()
    atoms = water_cluster(3, seed=1)
    induced = float(outputs(model, atoms)["induced_charges"].sum())
    assert abs(induced) > 1e-3
    exact = finite_difference(model, atoms, induced_moment).numpy()
    z = born_charges_multipole(model, atoms)
    assert np.abs(z["Z_dq"] - exact).max() < 1e-7
    assert np.abs(z["Z_dq"].sum(0) - induced * np.eye(3)).max() < 1e-10
    assert np.abs(z["Z"].sum(0) - induced * np.eye(3)).max() < 1e-10


def test_the_sum_rule_keeps_it_along_a_slab_normal():
    """On a slab the induced charge's moment moves with the atoms along the normal only."""
    model = multipole_model(
        multipole_lr(neutral=False, slab=True), num_interactions=1
    ).eval()
    atoms = rocksalt_slab(reps=3)
    induced = float(outputs(model, atoms)["induced_charges"].sum())
    assert abs(induced) > 1e-3
    raw = born_charges_multipole(model, atoms, sum_rule=False)["Z_dq"]
    z = born_charges_multipole(model, atoms)["Z_dq"]
    normal = np.array([0.0, 0.0, 1.0])
    assert np.abs(z.sum(0) - induced * np.outer(normal, normal)).max() < 1e-10
    assert np.abs(z[:, 2] - raw[:, 2]).max() < 1e-10  # the normal row was exact already


def test_born_method_is_validated(model):
    from mace_lr.model.born import born_charges_reference

    atoms = water_cluster(3, seed=1)
    with pytest.raises(ValueError, match="method must be one of"):
        born_charges_multipole(model, atoms, method="rows")
    two = multipole_model(num_interactions=2).eval()
    with pytest.raises(ValueError, match="one r_max"):
        born_charges_reference(two, atoms, method="edges")
    # auto falls back to the Jacobian for two layers
    born_charges_multipole(two, atoms)


@pytest.mark.parametrize("charge", [0.0, 1.0])
def test_the_default_charge_part_is_the_pair_form(model, charge):
    """Since 2026-11-24 ``Z_q`` is the pair form by default (the user's
    decision): it is ``Z_q_pair`` up to the sum rule's round-off shift, and
    ``form="moment"`` gives the moment form, reported as ``Z_q_moment`` either
    way."""
    atoms = water_box(4, box=9.0, seed=0)
    atoms.info["total_charge"] = charge
    pair = born_charges_multipole(model, atoms)
    moment = born_charges_multipole(model, atoms, form="moment")
    assert np.abs(pair["Z_q"] - pair["Z_q_pair"]).max() < 1e-10
    assert np.abs(pair["Z"] - (pair["Z_q"] + pair["Z_dq"] + pair["Z_u"])).max() == 0
    raw = born_charges_multipole(model, atoms, sum_rule=False, form="moment")
    assert np.abs(raw["Z_q"] - raw["Z_q_moment"]).max() == 0
    assert np.abs(moment["Z_q_moment"] - pair["Z_q_moment"]).max() == 0
    assert np.abs(pair["Z_q"] - moment["Z_q"]).max() > 1e-4
    with pytest.raises(ValueError, match="form must be one of"):
        born_charges_multipole(model, atoms, form="berry")

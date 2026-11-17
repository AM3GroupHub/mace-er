"""The ASE calculator returns exactly what the model computes, plus the extras."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from ase.calculators.calculator import PropertyNotImplementedError
from ase.stress import full_3x3_to_voigt_6_stress

from mace_lr.ase import LongRangeCalculator
from mace_lr.lr import IsolatedLongRangeEnergy
from tests.model_utils import (
    PME_LR,
    make_model,
    make_short_range_model,
    rocksalt_slab,
    to_batch,
    water_box,
    water_cluster,
)


def _calc(device, **kwargs):
    """A calculator and the model it runs: on a GPU with cuEquivariance
    installed that is its converted copy (the default), not ``model``."""
    model = kwargs.pop("model", None) or make_model(lr_arguments=PME_LR, device=device)
    calc = LongRangeCalculator(
        models=[model], device=device, default_dtype="float64", **kwargs
    )
    return calc, calc.models[0]


def test_matches_the_model_forward(device):
    calc, model = _calc(device)
    atoms = water_box(4, 6.0, 0)
    atoms.calc = calc
    energy, forces, stress = (
        atoms.get_potential_energy(),
        atoms.get_forces(),
        atoms.get_stress(),
    )
    out = model(
        to_batch([atoms], device=device), compute_force=True, compute_stress=True
    )
    assert abs(energy - float(out["energy"])) <= 1e-10
    assert np.abs(forces - out["forces"].cpu().numpy()).max() <= 1e-10
    assert (
        np.abs(
            stress - full_3x3_to_voigt_6_stress(out["stress"][0].cpu().numpy())
        ).max()
        <= 1e-10
    )
    res = calc.results
    assert abs(res["energy_short_range"] + res["energy_long_range"] - energy) <= 1e-10
    assert abs(res["energies"].sum() - energy) <= 1e-9  # node energies include E_lr
    assert np.abs(res["charges"] - out["charges"].detach().cpu().numpy()).max() <= 1e-12
    assert res["node_lr_energy"].shape == (len(atoms),)
    for key in ("charges", "energy_long_range", "energy_short_range"):
        assert key in calc.implemented_properties


def test_total_charge_from_either_info_key(device):
    calc, _ = _calc(device)
    for key in ("charge", "total_charge"):
        atoms = water_box(4, 6.0, 0)
        atoms.info[key] = 1.0
        atoms.calc = calc
        atoms.get_potential_energy()
        assert abs(calc.results["charges"].sum() - 1.0) <= 1e-10
    atoms = water_box(4, 6.0, 0)
    atoms.info["charge"], atoms.info["total_charge"] = 1.0, 1.0  # agreeing: fine
    atoms.calc = calc
    atoms.get_potential_energy()
    atoms.info["total_charge"] = 0.0
    atoms.calc = calc
    with pytest.raises(ValueError, match="disagree"):
        atoms.get_potential_energy()


def test_custom_total_charge_key(device):
    info_keys = {"total_charge": "net_charge", "total_spin": "spin"}
    calc, _ = _calc(device, info_keys=info_keys)
    atoms = water_box()
    atoms.calc = calc
    for charge in (1.0, -1.0):
        atoms.info["net_charge"] = charge
        atoms.get_potential_energy()
        assert calc.results["charges"].sum() == pytest.approx(charge, abs=1e-10)
    assert info_keys["total_charge"] == "net_charge"


def test_node_long_range_energies_use_the_calculators_energy_units(device):
    calc, _ = _calc(device, energy_units_to_eV=2.0)
    calc.get_potential_energy(water_box())
    assert calc.results["node_lr_energy"].sum() == pytest.approx(
        calc.results["energy_long_range"], abs=1e-10
    )


def test_long_range_override_switches_the_backend(device):
    pme, _ = _calc(device)
    ewald, _ = _calc(device, long_range={"method": "ewald", "accuracy": 1e-8})
    atoms = water_box(4, 6.0, 0)
    e_pme, e_ewald = pme.get_potential_energy(atoms), ewald.get_potential_energy(atoms)
    assert abs(e_pme - e_ewald) <= 1e-4 * abs(e_ewald)
    assert ewald.long_range_models[0].lr_settings.reciprocal["method"] == "ewald"
    pme.set_long_range(method="ewald", accuracy=1e-8)
    assert abs(pme.get_potential_energy(atoms) - e_ewald) <= 1e-12
    with pytest.raises(ValueError, match="alpha is fixed"):
        pme.set_long_range(alpha=0.4)


def test_molecule_uses_the_isolated_term_and_has_no_stress(device):
    calc, model = _calc(device)
    mol = water_cluster(3, seed=0)
    mol.calc = calc
    energy = mol.get_potential_energy()
    out = model(to_batch([mol], device=device), compute_force=False)
    assert abs(energy - float(out["energy"])) <= 1e-10
    q = torch.tensor(calc.results["charges"], dtype=torch.float64, device=device)
    pos = torch.tensor(mol.get_positions(), dtype=torch.float64, device=device)
    isolated = float(
        IsolatedLongRangeEnergy(alpha=model.lr_settings.alpha)(pos, q).sum()
    )
    assert abs(calc.results["energy_long_range"] - isolated) <= 1e-10
    assert "stress" not in calc.results
    with pytest.raises(PropertyNotImplementedError):
        mol.get_stress()


def test_slab_needs_the_correction(device):
    calc, _ = _calc(device)
    slab = rocksalt_slab()
    slab.calc = calc
    with pytest.raises(ValueError, match="slab_correction"):
        slab.get_potential_energy()
    with_yb, model = _calc(
        device, long_range={"slab_correction": True, "slab_open_axis_length": 30.0}
    )
    slab.calc = with_yb
    energy = slab.get_potential_energy()
    out = model(to_batch([slab], device=device), compute_force=False)
    assert abs(energy - float(out["energy"])) <= 1e-10
    assert "stress" not in with_yb.results  # not fully periodic


def test_compile_and_oeq_are_refused(device):
    """cuEquivariance is supported (tests/test_cueq.py); compile and OEQ are not."""
    model = make_model(lr_arguments=PME_LR, device=device)
    with pytest.raises(ValueError, match="compile_mode"):
        LongRangeCalculator(models=[model], device=device, compile_mode="default")
    with pytest.raises(ValueError, match="OEQ"):
        LongRangeCalculator(models=[model], device=device, enable_oeq=True)


def test_plain_scale_shift_mace_is_accepted(device):
    calc = LongRangeCalculator(
        models=[make_short_range_model(device=device)],
        device=device,
        default_dtype="float64",
    )
    atoms = water_box(3, 6.0, 1)
    atoms.calc = calc
    atoms.get_potential_energy()
    assert not calc.is_long_range
    assert "charges" not in calc.results and "energy_long_range" not in calc.results


def test_eps_inf_scales_the_reported_charges_only(device):
    """The engine's convention: ``charges`` (and ``charges_raw``) times
    ``sqrt(eps_inf)``; energies and forces never change with it."""
    model = make_model(lr_arguments=PME_LR, device=device)
    atoms = water_box(4, 6.0, 0)
    plain, _ = _calc(device, model=model)
    screened, _ = _calc(device, model=model, eps_inf=4.0)
    assert plain.eps_inf == 1.0 and screened.eps_inf == 4.0
    e0, f0 = plain.get_potential_energy(atoms), plain.get_forces(atoms)
    atoms.calc = screened
    e1, f1 = atoms.get_potential_energy(), atoms.get_forces()
    assert abs(e1 - e0) <= 1e-12
    assert np.abs(f1 - f0).max() <= 1e-12
    for key in ("energy_long_range", "energy_short_range"):
        assert abs(screened.results[key] - plain.results[key]) <= 1e-12
    for key in ("charges", "charges_raw"):
        assert np.abs(screened.results[key] - 2.0 * plain.results[key]).max() <= 1e-12
    assert np.abs(atoms.get_charges() - 2.0 * plain.results["charges"]).max() <= 1e-12


def test_eps_inf_is_validated_and_needs_charges(device):
    model = make_model(lr_arguments=PME_LR, device=device)
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError, match="eps_inf"):
            _calc(device, model=model, eps_inf=bad)
    with pytest.raises(TypeError, match="eps_inf"):
        _calc(device, model=model, eps_inf=True)
    with pytest.raises(ValueError, match="eps_inf"):
        _calc(device, model=make_short_range_model(device=device), eps_inf=4.0)
    _calc(device, model=make_short_range_model(device=device), eps_inf=1.0)


def test_loads_a_pickled_model_from_disk(device, tmp_path):
    model = make_model(lr_arguments=PME_LR, device=device)
    path = tmp_path / "tiny.model"
    torch.save(model, path)
    calc = LongRangeCalculator(
        model_paths=str(path), device=device, default_dtype="float64"
    )
    atoms = water_box(4, 6.0, 0)
    reference = LongRangeCalculator(
        models=[model], device=device, default_dtype="float64"
    ).get_potential_energy(atoms)
    assert abs(calc.get_potential_energy(atoms) - reference) <= 1e-10


def test_the_chunked_isolated_kernel_matches_the_dense_one(device):
    dense, _ = _calc(device)
    chunked, _ = _calc(device, long_range={"isolated_kernel": "chunked"})
    mol = water_cluster(4, seed=1)
    e_dense = dense.get_potential_energy(mol.copy())
    f_dense = dense.get_forces(mol.copy())
    e_chunked = chunked.get_potential_energy(mol.copy())
    f_chunked = chunked.get_forces(mol.copy())
    assert abs(e_dense - e_chunked) <= 1e-10
    np.testing.assert_allclose(f_dense, f_chunked, atol=1e-10)

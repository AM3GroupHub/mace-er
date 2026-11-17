"""Mesh-follows-cell (deepmd-lr's ``max(trained, ceil(2 alpha L))``).

A model trained on a 12.4 Å cell with a fixed 10³ mesh meshes a 2x2x2
supercell at 2.5 Å unless the mesh grows with it. The term's
``mesh_follow_cell`` grows each fixed axis to ``ceil(2 alpha L)`` and never
shrinks it; the calculator's default ``"once"`` applies that to the first
cell and freezes it (NPT stays smooth), ``"always"`` re-derives it every
call, ``"never"`` keeps the model's mesh.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mace_lr.ase import LongRangeCalculator
from mace_lr.lr.term import LongRangeEnergy, follow_cell_mesh
from tests.model_utils import make_model, to_batch, water_box

LR = {
    "reciprocal": {
        "alpha": 0.6,
        "method": "pme",
        "mesh_dimensions": [8, 8, 8],
        "spline_order": 6,
    }
}


def _cell(length):
    return torch.eye(3, dtype=torch.float64) * length


def test_the_rule():
    assert follow_cell_mesh(0.4, 12.429) == 10
    assert follow_cell_mesh(0.4, 24.858) == 20
    assert follow_cell_mesh(0.4, 12.5) == 10  # exactly 2 alpha L = 10
    assert follow_cell_mesh(0.4, 1.0) == 2
    term = LongRangeEnergy(
        alpha=0.4, mesh_dimensions=[10, 10, 10], mesh_follow_cell=True
    )
    assert term.mesh_for_cell(_cell(24.858)) == (20, 20, 20)
    assert term.mesh_for_cell(_cell(5.0)) == (10, 10, 10)  # never shrinks
    fixed = LongRangeEnergy(alpha=0.4, mesh_dimensions=[10, 10, 10])
    assert fixed.mesh_for_cell(_cell(24.858)) == (10, 10, 10)


def test_settings():
    term = LongRangeEnergy(
        alpha=0.4, mesh_dimensions=[10, 10, 10], mesh_follow_cell=True
    )
    again = LongRangeEnergy.deserialize(term.serialize())
    assert again.mesh_follow_cell
    assert "mesh_follow_cell" not in LongRangeEnergy(alpha=0.4).serialize()
    with pytest.raises(ValueError, match="mesh_follow_cell"):
        LongRangeEnergy(alpha=0.4, method="ewald", mesh_follow_cell=True)
    model = make_model(lr_arguments=LR)
    model.set_long_range(mesh_follow_cell=True)
    assert model.long_range_energy.mesh_follow_cell
    model.set_long_range(method="ewald")
    assert model.lr_settings.reciprocal["method"] == "ewald"


def _calc(tmp_path, mode):
    path = tmp_path / "m.model"
    torch.save(make_model(lr_arguments=LR), path)
    return LongRangeCalculator(
        model_paths=str(path), default_dtype="float64", mesh_follow_cell=mode
    )


def test_calculator_once_sizes_from_the_first_cell_and_freezes(tmp_path):
    calc = _calc(tmp_path, "once")
    atoms = water_box(12, 12.0, 0)
    atoms.calc = calc
    atoms.get_potential_energy()
    term = calc.models[0].long_range_energy
    assert tuple(term.mesh_dimensions) == (15, 15, 15)  # ceil(2 * 0.6 * 12) = 15 > 8
    assert not term.mesh_follow_cell
    atoms.set_cell(atoms.cell * 1.2, scale_atoms=True)
    atoms.get_potential_energy()
    assert tuple(calc.models[0].long_range_energy.mesh_dimensions) == (15, 15, 15)
    # what the calculator computed equals the model on that mesh
    model = make_model(lr_arguments=LR)
    model.set_long_range(mesh_dimensions=[15, 15, 15])
    e = float(model(to_batch([atoms]), compute_force=False)["energy"])
    assert atoms.get_potential_energy() == pytest.approx(e, abs=1e-8)


def test_calculator_never_and_always(tmp_path):
    atoms = water_box(12, 12.0, 0)
    never = _calc(tmp_path, "never")
    atoms.calc = never
    atoms.get_potential_energy()
    assert tuple(never.models[0].long_range_energy.mesh_dimensions) == (8, 8, 8)
    always = _calc(tmp_path, "always")
    assert always.models[0].long_range_energy.mesh_follow_cell
    atoms.calc = always
    e_always = atoms.get_potential_energy()
    once = _calc(tmp_path, "once")
    atoms.calc = once
    assert atoms.get_potential_energy() == pytest.approx(e_always, abs=1e-10)
    with pytest.raises(ValueError, match="mesh_follow_cell"):
        _calc(tmp_path, "sometimes")


def test_the_grown_mesh_is_closer_to_ewald(tmp_path):
    atoms = water_box(12, 12.0, 0)
    e = {}
    for mode in ("never", "once"):
        calc = _calc(tmp_path, mode)
        atoms.calc = calc
        atoms.get_potential_energy()
        e[mode] = float(calc.results["energy_long_range"])
    exact = _calc(tmp_path, "never")
    exact.set_long_range(method="ewald", accuracy=1e-10)
    atoms.calc = exact
    atoms.get_potential_energy()
    ref = float(exact.results["energy_long_range"])
    assert abs(e["once"] - ref) < abs(e["never"] - ref)
    assert np.isfinite(ref)


def test_the_calculator_and_the_engine_pick_the_same_mesh():
    """One rule: with the mesh following the cell every axis, fixed or
    spacing-derived, is at least ceil(2 alpha L), in the calculator's term as
    in the engine's (system_mesh), including at exact multiples."""
    from mace_lr.lr.system import system_mesh

    cubes = (12.0, 10.0 + 2e-15, 49.716)
    for settings in (
        {"alpha": 0.4, "mesh_spacing": 2.0},
        {"alpha": 0.5, "mesh_spacing": 1.0},
        {"alpha": 0.4, "mesh_dimensions": [10, 10, 10]},
    ):
        term = LongRangeEnergy(method="pme", mesh_follow_cell=True, **settings)
        for length in cubes:
            cell = torch.eye(3, dtype=torch.float64) * length
            assert term.mesh_for_cell(cell) == system_mesh(term.serialize(), cell)
    coarse = LongRangeEnergy(
        alpha=0.4, method="pme", mesh_spacing=2.0, mesh_follow_cell=True
    )
    assert coarse.mesh_for_cell(torch.eye(3, dtype=torch.float64) * 12.0) == (
        10,
        10,
        10,
    )


def test_the_multipole_rule(tmp_path):
    """A model with dipoles or induced terms meshes at h <= 1/(2.7 alpha),
    the 24^3 the water models trained on, where the charge rule leaves 2 meV/A."""
    from mace_lr.argcheck import LongRangeSettings
    from mace_lr.lr.term import default_mesh_spacing
    from tests.test_multipole_model import multipole_lr, multipole_model

    assert follow_cell_mesh(0.71, 12.43, multipoles=True) == 24
    assert follow_cell_mesh(0.71, 76.0, multipoles=True) == 146
    assert follow_cell_mesh(0.71, 76.0) == 108
    assert default_mesh_spacing(0.71, multipoles=True) == pytest.approx(
        1 / (2.7 * 0.71)
    )
    term = LongRangeEnergy(alpha=0.71, mesh_dimensions=[24, 24, 24])
    assert term.mesh_for_cell(_cell(76.0), follow=True) == (108, 108, 108)
    assert term.mesh_for_cell(_cell(76.0), follow=True, multipoles=True) == (146,) * 3

    pme = {"alpha": 0.71, "method": "pme"}
    spacing = {
        name: LongRangeSettings.from_dict(
            {"reciprocal": dict(pme), **extra}, r_max=4.5
        ).reciprocal["mesh_spacing"]
        for name, extra in (
            ("charges", {}),
            ("dipoles", {"dipole_net": {}}),
            ("alpha", {"induced_dipole": {}}),
            ("fixed", {"dipole_net": {}, "reciprocal": {**pme, "mesh_spacing": 0.6}}),
        )
    }
    assert spacing["charges"] == pytest.approx(1 / (2 * 0.71))
    assert spacing["dipoles"] == spacing["alpha"] == pytest.approx(1 / (2.7 * 0.71))
    assert spacing["fixed"] == 0.6

    lr = multipole_lr(method="pme")
    lr["reciprocal"]["alpha"] = 0.71
    model = multipole_model(lr, num_interactions=1).double()
    calc = LongRangeCalculator(models=[model], device="cpu", default_dtype="float64")
    atoms = water_box(4, 76.0, 0)
    calc._freeze_mesh(atoms)  # noqa: SLF001 -- the "once" sizing, without a PME call
    assert tuple(model.long_range_energy.mesh_dimensions) == (146, 146, 146)


def test_once_sizes_a_slab_from_its_open_axis_length():
    """A bulk-trained model (24^3) on a slab: "once" meshes the periodic rows and
    slab_open_axis_length at the rule, and refuses a slab without that length,
    whose open row would be MACE's neighbour-list padding."""
    from tests.test_multipole_model import multipole_lr, multipole_model

    lr = multipole_lr(method="pme")
    lr["reciprocal"]["alpha"] = 0.71
    atoms = water_box(4, 30.0, 0)
    atoms.set_pbc((True, True, False))
    slab = {"slab_correction": True, "slab_open_axis_length": 76.0}
    for model, expected in (
        (multipole_model(lr, num_interactions=1).double(), (58, 58, 146)),
        (make_model(lr_arguments=LR), (36, 36, 92)),  # alpha 0.6, charges: 2 alpha L
    ):
        calc = LongRangeCalculator(
            models=[model], device="cpu", default_dtype="float64", long_range=slab
        )
        calc._freeze_mesh(atoms)  # noqa: SLF001 -- the "once" sizing, without a PME call
        term = model.long_range_energy
        assert tuple(term.mesh_dimensions) == expected
        assert not term.mesh_follow_cell
    bare = LongRangeCalculator(
        models=[multipole_model(lr, num_interactions=1).double()],
        device="cpu",
        default_dtype="float64",
        long_range={"slab_correction": True},
    )
    with pytest.raises(ValueError, match="slab_open_axis_length"):
        bare._freeze_mesh(atoms)  # noqa: SLF001
    never = LongRangeCalculator(
        models=[multipole_model(lr, num_interactions=1).double()],
        device="cpu",
        default_dtype="float64",
        long_range={"slab_correction": True},
        mesh_follow_cell="never",
    )
    never._freeze_mesh(atoms)  # noqa: SLF001
    assert tuple(never.models[0].long_range_energy.mesh_dimensions) == (24, 24, 24)

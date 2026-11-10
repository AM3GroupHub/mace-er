"""The calculator's GPU graph equals MACE's host graph, and so do the results.

``LongRangeCalculator(neighbor_list="gpu")`` (:mod:`mace_lr.gpu_graph`) builds
the batch with the MD engine's neighbour list instead of matscipy and
``AtomicData.from_config``. The oracle is MACE's own path,
``neighbor_list="cpu"``, run on the same device:

* the batch: the same edge set ``(sender, receiver, S)``, the same shifts,
  and bitwise the same positions, padded cell, one-hot, head, pbc and
  per-graph inputs, for bulk (orthorhombic, triclinic, unwrapped), slabs
  (also tilted, and with atoms below z = 0), clusters, a cell a third of
  ``r_max`` (several images) and one under ``2 r_max``;
* the results: every key the calculator returns, for a short-range, a
  charge-only and a multipole model on those geometries, and with a total
  charge, a second head, each ``mesh_follow_cell`` mode, ``eps_inf``, a charge
  filter, float32, cuEquivariance (short-range and charge-only: the
  conversion refuses multipole models), the Hessian and a slab whose
  long-range term reads MACE's padded cell row;
* reuse: one calculator through moving atoms, a changing cell, a new
  structure and a neighbour matrix that overflows;
* the same graph outside the calculator: ``data_loader(neighbor_list="gpu")``
  batches of mixed frames, Born charges (both charge forms, and every part of
  a multipole model's) and ``mace_lr_eval_configs --neighbor_list gpu``.

The tolerance is float64 round-off (1e-10): the edges come in another order
within each sender and PME spreads with atomics.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from ase import Atoms

from mace_lr import cueq
from mace_lr.ase import LongRangeCalculator
from mace_lr.gpu_graph import mace_cell, search_box
from mace_lr.io import DeviceLoader, data_loader
from mace_lr.model.born import (
    BORN_FORMS,
    born_charges_multipole,
    born_charges_reference,
)
from tests.model_utils import (
    PME_LR,
    R_MAX,
    make_model,
    make_short_range_model,
    rocksalt,
    rocksalt_slab,
    water_box,
    water_cluster,
)
from tests.test_multipole_model import multipole_lr, multipole_model

#: The per-structure fields ``from_config`` fills with zeros and the GPU batch leaves out.
LABEL_KEYS = {
    "weight",
    "energy_weight",
    "forces_weight",
    "stress_weight",
    "virials_weight",
    "dipole_weight",
    "charges_weight",
    "polarizability_weight",
    "forces",
    "energy",
    "stress",
    "virials",
    "dipole",
    "charges",
    "polarizability",
}
#: Fields that must be bitwise equal between the two batches.
EXACT_KEYS = (
    "positions",
    "cell",
    "node_attrs",
    "head",
    "pbc",
    "total_charge",
    "total_spin",
    "elec_temp",
    "batch",
    "ptr",
)
TOL = 1e-10
SLAB_LR = {"slab_correction": True, "slab_open_axis_length": 30.0}


# ------------------------------------------------------------------ systems
def _triclinic(atoms: Atoms) -> Atoms:
    cell = atoms.cell.array.copy()
    cell[1] += [1.5, 0.0, 0.0]
    cell[2] += [0.8, 1.1, 0.0]
    atoms.set_cell(cell, scale_atoms=True)
    return atoms


def _unwrapped(atoms: Atoms) -> Atoms:
    """Every third atom a cell vector or two outside the box, as MD leaves them."""
    cell = atoms.cell.array
    atoms.positions[::3] += 1.0 * cell[0] - 2.0 * cell[1] + cell[2]
    return atoms


def _tilted_slab() -> Atoms:
    atoms = rocksalt_slab(reps=2)
    cell = atoms.cell.array.copy()
    cell[1] += [1.4, 0.0, 0.0]
    atoms.set_cell(cell, scale_atoms=False)
    return atoms


def _out_of_plane_slab() -> Atoms:
    """A slab whose periodic rows have a component along the open axis."""
    atoms = rocksalt_slab(reps=2)
    cell = atoms.cell.array.copy()
    cell[0] += [0.0, 0.0, 0.7]
    atoms.set_cell(cell, scale_atoms=False)
    return atoms


def _slab_below_zero() -> Atoms:
    atoms = rocksalt_slab(reps=2)
    atoms.positions[:, 2] -= 6.0
    return atoms


def _centred_cluster() -> Atoms:
    atoms = water_cluster(4, box=6.0)
    atoms.positions -= 3.0
    return atoms


SYSTEMS = {
    "bulk": lambda: water_box(12, 7.0, 0),
    "triclinic": lambda: _triclinic(water_box(12, 7.0, 1)),
    "unwrapped": lambda: _unwrapped(water_box(12, 7.0, 2)),
    "small cell": lambda: rocksalt(reps=1, a=2.8),  # 2.8 A, r_max 4: images to +-2
    "below 2 r_max": lambda: water_box(6, 6.0, 3),
    "slab": lambda: rocksalt_slab(reps=2),
    "tilted slab": _tilted_slab,
    "out-of-plane slab": _out_of_plane_slab,
    "slab below z=0": _slab_below_zero,
    "cluster": lambda: water_cluster(3),
    "centred cluster": _centred_cluster,
}
#: The geometries the models are run on (each a different code path).
MODEL_SYSTEMS = (
    "bulk",
    "triclinic",
    "small cell",
    "below 2 r_max",
    "slab",
    "tilted slab",
    "cluster",
)


def _model(kind: str, system: str, **kwargs):
    slab = "slab" in system
    if kind == "short-range":
        return make_short_range_model(device="cuda", **kwargs)
    if kind == "charge-only":
        lr = copy.deepcopy(PME_LR)
        if slab:
            lr["reciprocal"].update(SLAB_LR)
        return make_model(lr_arguments=lr, device="cuda", **kwargs)
    model = multipole_model(multipole_lr(method="pme", slab=slab), **kwargs)
    return model.to(device="cuda", dtype=torch.float64)


def _calc(model, path: str, **kwargs) -> LongRangeCalculator:
    kwargs.setdefault("default_dtype", "float64")
    return LongRangeCalculator(
        models=[copy.deepcopy(model)], device="cuda", neighbor_list=path, **kwargs
    )


def _results(calc: LongRangeCalculator, atoms: Atoms) -> dict:
    atoms = atoms.copy()
    atoms.calc = calc
    atoms.get_potential_energy()
    if atoms.pbc.all():  # stress="auto" evaluates the stress only on request
        atoms.get_stress()
    return dict(calc.results)


def _assert_same(gpu: dict, cpu: dict, rtol=TOL, atol=TOL) -> None:
    assert set(gpu) == set(cpu)
    for key, value in cpu.items():
        np.testing.assert_allclose(
            np.asarray(gpu[key]), np.asarray(value), rtol=rtol, atol=atol, err_msg=key
        )


def _both(model, atoms: Atoms, **kwargs) -> tuple[dict, dict]:
    return (
        _results(_calc(model, "gpu", **kwargs), atoms),
        _results(_calc(model, "cpu", **kwargs), atoms),
    )


def _edge_rows(batch) -> tuple[np.ndarray, np.ndarray]:
    """The edges as sorted ``(sender, receiver, S)`` rows, and the sort order."""
    index = batch["edge_index"].cpu().numpy()
    shifts = np.rint(batch["unit_shifts"].cpu().numpy()).astype(np.int64)
    rows = np.concatenate([index.T, shifts], axis=1)
    order = np.lexsort(rows.T[::-1])
    return rows[order], order


def _assert_same_batch(gpu, cpu) -> None:
    gpu_rows, gpu_order = _edge_rows(gpu)
    cpu_rows, cpu_order = _edge_rows(cpu)
    assert gpu_rows.shape == cpu_rows.shape
    np.testing.assert_array_equal(gpu_rows, cpu_rows)
    # S H in float64 (numpy's dot against three row products), then cast: one
    # float64 ulp apart can round to neighbouring float32 values.
    shifts = cpu["shifts"]
    eps = torch.finfo(shifts.dtype).eps
    torch.testing.assert_close(
        gpu["shifts"][gpu_order],
        shifts[cpu_order],
        rtol=0,
        atol=4 * eps * max([1.0, *shifts.abs().reshape(-1).tolist()]),
    )
    for key in EXACT_KEYS:
        assert gpu[key].dtype == cpu[key].dtype, key
        assert torch.equal(gpu[key].cpu(), cpu[key].cpu()), key
    assert set(gpu.keys) <= set(cpu.keys)
    assert set(cpu.keys) - set(gpu.keys) <= LABEL_KEYS


@pytest.fixture
def restore_dtype():
    yield
    torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------- host geometry
@pytest.mark.parametrize("system", sorted(SYSTEMS))
def test_the_padded_cell_is_mace_s(system):
    """``mace_cell`` is ``get_neighborhood``'s cell, bit for bit."""
    from mace.data.neighborhood import get_neighborhood

    atoms = SYSTEMS[system]()
    pbc = tuple(bool(p) for p in atoms.pbc)
    positions = atoms.get_positions()
    *_, cell = get_neighborhood(
        positions, cutoff=R_MAX, pbc=pbc, cell=np.array(atoms.get_cell())
    )
    np.testing.assert_array_equal(
        mace_cell(atoms.cell.array, pbc, positions, R_MAX), cell
    )


@pytest.mark.parametrize("system", sorted(SYSTEMS))
def test_the_search_box_holds_the_atoms_on_its_open_axes(system):
    atoms = SYSTEMS[system]()
    pbc = np.asarray(atoms.pbc, dtype=bool)
    positions = atoms.get_positions()
    cell = mace_cell(atoms.cell.array, pbc, positions, R_MAX)
    box, shift = search_box(cell, pbc, positions, margin=2.0)
    np.testing.assert_array_equal(box[pbc], cell[pbc])
    if pbc.all():
        assert shift is None
        return
    for axis in np.flatnonzero(~pbc):  # MACE's direction for the padding row
        assert np.count_nonzero(box[axis]) == 1 and box[axis, axis] > 0
    s = (positions + shift) @ np.linalg.inv(box)
    open_s = s[:, ~pbc]
    assert (open_s > 0).all() and (open_s < 1).all()
    margin = 2.0 / np.diag(box)[~pbc]
    np.testing.assert_allclose(open_s.min(axis=0), margin, rtol=1e-12)
    np.testing.assert_allclose(1 - open_s.max(axis=0), margin, rtol=1e-12)
    # A translation along the open axes only: the periodic coordinates stay.
    np.testing.assert_allclose(
        s[:, pbc], (positions @ np.linalg.inv(box))[:, pbc], rtol=0, atol=1e-12
    )


def test_the_option_is_checked():
    model = make_short_range_model()
    with pytest.raises(ValueError, match="neighbor_list must be one of"):
        LongRangeCalculator(models=[model], neighbor_list="matscipy")
    with pytest.raises(ValueError, match="needs a CUDA device"):
        LongRangeCalculator(models=[model], device="cpu", neighbor_list="gpu")
    calc = LongRangeCalculator(models=[model], device="cpu", default_dtype="float64")
    assert calc.neighbor_list == "cpu" and calc._gpu_graph is None


# ---------------------------------------------------------------- batches
@pytest.mark.gpu
def test_the_gpu_path_is_the_default_on_cuda():
    model = make_short_range_model(device="cuda")
    assert _calc(model, "auto").neighbor_list == "gpu"


@pytest.mark.gpu
@pytest.mark.parametrize("system", sorted(SYSTEMS))
def test_the_batch_is_mace_s(system):
    atoms = SYSTEMS[system]()
    atoms.info["charge"] = -1.0
    atoms.info["spin"] = 2.0
    model = make_short_range_model(device="cuda")
    gpu = _calc(model, "gpu")._atoms_to_batch(atoms)
    cpu = _calc(model, "cpu")._atoms_to_batch(atoms)
    assert gpu["edge_index"].is_cuda and gpu["positions"].is_cuda
    _assert_same_batch(gpu, cpu)


@pytest.mark.gpu
def test_the_float32_batch_is_mace_s(restore_dtype):
    model = make_short_range_model(device="cuda", dtype=torch.float32)
    for system in ("triclinic", "slab", "cluster"):
        atoms = SYSTEMS[system]()
        gpu = _calc(model, "gpu", default_dtype="float32")._atoms_to_batch(atoms)
        cpu = _calc(model, "cpu", default_dtype="float32")._atoms_to_batch(atoms)
        assert gpu["positions"].dtype == torch.float32
        _assert_same_batch(gpu, cpu)


@pytest.mark.gpu
def test_extra_properties_are_passed_on_as_from_config_does():
    atoms = SYSTEMS["bulk"]()
    atoms.arrays["charges"] = np.linspace(-1, 1, len(atoms))  # MACE's "Qs"
    atoms.arrays["tag"] = np.ones((len(atoms), 2))
    model = make_short_range_model(device="cuda")
    batches = [
        _calc(model, path, arrays_keys={"tag": "tag"})._atoms_to_batch(atoms)
        for path in ("gpu", "cpu")
    ]
    for key in ("Qs", "tag"):
        assert torch.equal(batches[0][key].cpu(), batches[1][key].cpu()), key


@pytest.mark.gpu
def test_an_element_outside_the_table_is_refused():
    atoms = water_box(4, 6.0, 0)
    atoms.numbers[0] = 6
    with pytest.raises(ValueError, match="not in the model's table"):
        _calc(make_short_range_model(device="cuda"), "gpu")._atoms_to_batch(atoms)


# ---------------------------------------------------------------- results
@pytest.mark.gpu
@pytest.mark.parametrize("system", MODEL_SYSTEMS)
@pytest.mark.parametrize("kind", ["short-range", "charge-only", "multipole"])
def test_the_results_are_mace_s(kind, system):
    atoms = SYSTEMS[system]()
    kwargs = (
        {"long_range": SLAB_LR} if "slab" in system and kind != "short-range" else {}
    )
    if kind == "multipole":
        kwargs["eps_inf"] = 1.78
    gpu, cpu = _both(_model(kind, system), atoms, **kwargs)
    _assert_same(gpu, cpu)
    if kind == "multipole":
        assert {"induced_dipoles", "polarizability", "eps_e"} <= set(gpu)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["charge-only", "multipole"])
@pytest.mark.parametrize("system", ["bulk", "slab", "cluster"])
def test_a_total_charge(kind, system):
    atoms = SYSTEMS[system]()
    atoms.info["charge"] = 1.0
    kwargs = {"long_range": SLAB_LR} if "slab" in system else {}
    gpu, cpu = _both(_model(kind, system), atoms, **kwargs)
    _assert_same(gpu, cpu)
    assert gpu["charges"].sum() == pytest.approx(1.0, abs=1e-10)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["charge-only", "multipole"])
def test_a_second_head(kind):
    model = _model(kind, "bulk", heads=("Default", "second"))
    atoms = SYSTEMS["bulk"]()
    gpu, cpu = _both(model, atoms, head="second")
    _assert_same(gpu, cpu)
    default = _results(_calc(model, "gpu", head="Default"), atoms)
    assert abs(default["energy"] - gpu["energy"]) > 1e-6  # the head took effect


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["once", "always", "never"])
def test_mesh_follow_cell(mode):
    """Through a cell that grows by 3 % a call, which "always" re-meshes."""
    model = _model("multipole", "bulk")
    atoms = SYSTEMS["bulk"]()
    calcs = {path: _calc(model, path, mesh_follow_cell=mode) for path in ("gpu", "cpu")}
    for _ in range(3):
        _assert_same(*(_results(calcs[p], atoms) for p in ("gpu", "cpu")))
        atoms.set_cell(atoms.cell.array * 1.03, scale_atoms=True)


@pytest.mark.gpu
def test_a_slab_without_its_open_length_reads_the_padded_row():
    """The slab term takes the open axis from the cell's row, MACE's padding,
    when ``slab_open_axis_length`` is unset: that row must be MACE's."""
    lr = copy.deepcopy(PME_LR)
    lr["reciprocal"]["slab_correction"] = True
    model = make_model(lr_arguments=lr, device="cuda")
    atoms = SYSTEMS["slab"]()
    gpu, cpu = _both(model, atoms, mesh_follow_cell="never")
    _assert_same(gpu, cpu)


@pytest.mark.gpu
def test_a_charge_filter():
    model = _model("charge-only", "bulk")
    atoms = SYSTEMS["bulk"]()
    gpu, cpu = _both(model, atoms, charge_filter=(1e-3, 5e-4))
    _assert_same(gpu, cpu)


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["charge-only", "multipole"])
def test_float32(kind, restore_dtype):
    model = _model(kind, "bulk").float()
    gpu, cpu = _both(model, SYSTEMS["bulk"](), default_dtype="float32")
    _assert_same(gpu, cpu, rtol=1e-5, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.skipif(not cueq.available(), reason="cuEquivariance is not installed")
# Models with dipoles or induced terms are refused by the cuEquivariance
# conversion itself (docs/multipoles.md), on either path.
@pytest.mark.parametrize("kind", ["short-range", "charge-only"])
@pytest.mark.parametrize("system", ["bulk", "slab"])
def test_cuequivariance(kind, system):
    kwargs = {"long_range": SLAB_LR} if "slab" in system else {}
    gpu, cpu = _both(
        _model(kind, system), SYSTEMS[system](), enable_cueq=True, **kwargs
    )
    _assert_same(gpu, cpu)


@pytest.mark.gpu
@pytest.mark.parametrize("system", ["bulk", "cluster"])
def test_the_hessian(system):
    model = _model("charge-only", system)
    atoms = water_box(3, 6.0, 0) if system == "bulk" else water_cluster(3)
    hessians = [_calc(model, path).get_hessian(atoms.copy()) for path in ("gpu", "cpu")]
    np.testing.assert_allclose(hessians[0], hessians[1], rtol=TOL, atol=TOL)


# ------------------------------------------------------------------ reuse
@pytest.mark.gpu
@pytest.mark.parametrize("system", ["bulk", "slab", "cluster"])
def test_one_calculator_through_a_trajectory(system):
    """Moving atoms (the whole set drifting across the faces), a cell that
    changes, then another structure with more atoms: the kept list follows,
    or is rebuilt."""
    kwargs = {"long_range": SLAB_LR} if "slab" in system else {}
    model = _model("charge-only", system)
    calcs = {
        p: _calc(model, p, mesh_follow_cell="never", **kwargs) for p in ("gpu", "cpu")
    }
    atoms = SYSTEMS[system]()
    drift = (
        0.37 * atoms.cell.array[0] if atoms.pbc.any() else np.array([1.3, -0.7, 2.1])
    )
    rng = np.random.default_rng(0)
    for step in range(4):
        atoms.positions += drift + rng.normal(scale=0.05, size=atoms.positions.shape)
        if atoms.pbc.all():
            atoms.set_cell(atoms.cell.array * (1.0 + 0.02 * step), scale_atoms=True)
        _assert_same(*(_results(calcs[p], atoms) for p in ("gpu", "cpu")))
    graph = calcs["gpu"]._gpu_graph
    kept = graph.nlist
    bigger = atoms.repeat((2, 2, 1)) if atoms.pbc.any() else water_cluster(6, seed=1)
    _assert_same(*(_results(calcs[p], bigger) for p in ("gpu", "cpu")))
    assert graph.nlist is not kept  # a new atom count: a new list


@pytest.mark.gpu
def test_a_neighbour_matrix_that_overflows_is_grown():
    """Sized on a dilute box, then compressed to five times the density."""
    model = _model("charge-only", "bulk")
    calcs = {p: _calc(model, p, mesh_follow_cell="never") for p in ("gpu", "cpu")}
    atoms = water_box(12, 10.0, 0)
    _assert_same(*(_results(calcs[p], atoms) for p in ("gpu", "cpu")))
    nlist = calcs["gpu"]._gpu_graph.nlist
    before = nlist.max_neighbors
    atoms.set_cell(atoms.cell.array * 0.58, scale_atoms=True)
    _assert_same(*(_results(calcs[p], atoms) for p in ("gpu", "cpu")))
    assert calcs["gpu"]._gpu_graph.nlist is nlist
    assert nlist.resizes > 0 and nlist.max_neighbors > before


# -------------------------------------------- data_loader, Born charges, the CLI
#: Frames of different sizes and boundaries, batched together.
MIXED = ("bulk", "slab", "cluster", "triclinic", "small cell")


def _mixed_frames() -> list[Atoms]:
    frames = [SYSTEMS[name]() for name in MIXED]
    frames[0].info["total_charge"] = 1.0
    frames[2].info["total_charge"] = -1.0
    return frames


@pytest.mark.gpu
def test_the_data_loader_batches_are_mace_s():
    """Batches of 2 (the last one short), mixed boundaries and total charges."""
    frames = _mixed_frames()
    model = _model("charge-only", "slab")  # the slab term reaches the slab only
    loaders = {
        p: data_loader(model, frames, batch_size=2, device="cuda", neighbor_list=p)
        for p in ("gpu", "cpu")
    }
    assert isinstance(loaders["gpu"], DeviceLoader) and len(loaders["gpu"]) == 3
    for gpu, cpu in zip(loaders["gpu"], loaders["cpu"], strict=True):
        cpu = cpu.to("cuda")
        _assert_same_batch(gpu, cpu)
        outs = [model(b.to_dict(), compute_force=True) for b in (gpu, cpu)]
        for key in ("energy", "forces", "charges", "energy_long_range"):
            torch.testing.assert_close(
                outs[0][key], outs[1][key], rtol=TOL, atol=TOL, msg=key
            )


@pytest.mark.gpu
@pytest.mark.parametrize("system", ["bulk", "slab", "cluster"])
def test_born_charges_are_mace_s(system):
    """One layer, cells over twice ``r_max``: the reference's own conditions."""
    atoms = {
        "bulk": lambda: water_box(8, 9.0, 0),
        "slab": lambda: rocksalt_slab(reps=4),
        "cluster": lambda: water_cluster(3),
    }[system]()
    slab = system == "slab"
    lr = copy.deepcopy(PME_LR)
    if slab:
        lr["reciprocal"].update(SLAB_LR)
    charge = make_model(lr_arguments=lr, device="cuda", num_interactions=1)
    for form in BORN_FORMS:
        z = [
            born_charges_reference(charge, atoms, form=form, neighbor_list=p)
            for p in ("gpu", "cpu")
        ]
        np.testing.assert_allclose(z[0], z[1], rtol=TOL, atol=TOL, err_msg=form)
    multi = multipole_model(multipole_lr(method="pme", slab=slab), num_interactions=1)
    multi = multi.to(device="cuda", dtype=torch.float64)
    parts = [
        born_charges_multipole(multi, atoms, neighbor_list=p) for p in ("gpu", "cpu")
    ]
    _assert_same(parts[0], parts[1])


@pytest.mark.gpu
def test_eval_configs_is_mace_s(tmp_path):
    import ase.io

    from mace_lr.cli import eval_configs

    model = multipole_model(multipole_lr(method="pme", slab=True), num_interactions=1)
    path = tmp_path / "multipole.model"
    torch.save(model, path)
    ase.io.write(tmp_path / "frames.xyz", _mixed_frames())
    written = {}
    for p in ("gpu", "cpu"):
        args = eval_configs.build_parser().parse_args(
            [
                "--configs",
                str(tmp_path / "frames.xyz"),
                "--model",
                str(path),
                "--output",
                str(tmp_path / f"{p}.xyz"),
                "--device",
                "cuda",
                "--batch_size",
                "2",
                "--eps_inf",
                "1.78",
                "--neighbor_list",
                p,
            ]
        )
        written[p] = eval_configs.run(args)  # the frames before the text round trip
    for gpu, cpu in zip(written["gpu"], written["cpu"], strict=True):
        keys = [k for k in cpu.arrays if k.startswith("MACE_")]
        assert keys and keys == [k for k in gpu.arrays if k.startswith("MACE_")]
        for key in keys:
            np.testing.assert_allclose(
                gpu.arrays[key], cpu.arrays[key], rtol=TOL, atol=TOL, err_msg=key
            )
        info = [k for k in cpu.info if k.startswith("MACE_")]
        assert "MACE_polarizability" in info
        for key in info:
            np.testing.assert_allclose(
                gpu.info[key], cpu.info[key], rtol=TOL, atol=TOL, err_msg=key
            )

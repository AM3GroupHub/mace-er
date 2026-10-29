"""Shared fixtures for the MD-engine tests (``mace_lr.nvalchemi``).

Mirrors deepmd-lr's ``tests/test_joint_model.py`` ``build()`` / ``frame()``
so the ported engine tests change little besides their imports. The model is
a tiny MACELR: one interaction layer (the engine's partitioned path needs a
receptive field of one r_max; ``build(layers=2, local=True)`` gives the
two-layer local stack that also has one), r_max 6 Å, ZBL pair repulsion and
the Agnesi transform, alpha 0.4,
PME on a fixed 15³ mesh (pinned so a strain finite difference never flips
the mesh), H and O. Types follow the model's ``atomic_numbers`` order:
``type_map == ["H", "O"]``.

Systems: ``frame`` (tensors with a batch axis) and ``frame_np`` (numpy, what
the evaluator takes) are ``model_utils.water_box`` with a 1 Å margin;
``atoms_of``, ``tensors_of`` and ``arrays_of`` convert between the forms,
``as_slab`` and ``as_cluster`` open a frame's axes and ``engine_batch`` makes
it a MACE batch for the model.
"""

from __future__ import annotations

import collections
import copy

import numpy as np
import torch
from mace.tools import AtomicNumberTable

from tests.model_utils import make_model, make_short_range_model, to_batch, water_box

DT = torch.float64
DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
)
TYPE_MAP = ["H", "O"]
Z_TABLE = AtomicNumberTable([1, 8])  # TYPE_MAP's atomic numbers
R_MAX = 6.0
LONG_RANGE = {
    "charge_net": {"type": "mlp", "neuron": [16], "charge_scale": 0.1},
    "reciprocal": {
        "alpha": 0.4,
        "method": "pme",
        "mesh_dimensions": [15, 15, 15],
        "spline_order": 6,
    },
}


def build(
    long_range: bool = True,
    layers: int = 1,
    seed: int = 42,
    lr_arguments: dict | None = None,
    heads=("Default",),
    device=DEVICE,
    **overrides,
):
    """A tiny MACELR (or, with ``long_range=False``, its ScaleShiftMACE twin)."""
    config = dict(
        seed=seed,
        device=device,
        dtype=DT,
        heads=heads,
        r_max=R_MAX,
        num_interactions=layers,
        z_table=Z_TABLE,
        pair_repulsion=True,
        distance_transform="Agnesi",
        avg_num_neighbors=20.0,
        **overrides,
    )
    if long_range:
        lr = copy.deepcopy(LONG_RANGE if lr_arguments is None else lr_arguments)
        model = make_model(lr_arguments=lr, **config)
    else:
        model = make_short_range_model(**config)
    model.eval()
    return model


def frame(n_mol: int = 4, box: float = 10.0, seed: int = 0, device=DEVICE):
    """A periodic water-like box with well-separated molecules: ``(coord (1, N, 3), atype (1, N), cell (1, 3, 3))``."""
    return tensors_of(water_box(n_mol, box, seed, margin=1.0), device)


def frame_np(n_mol: int = 4, box: float = 10.0, seed: int = 0):
    """``frame`` as the evaluator takes it: ``(coord (N, 3), atype (N,), cell (3, 3))`` numpy arrays."""
    return arrays_of(water_box(n_mol, box, seed, margin=1.0))


def atoms_of(coord, atype, cell, pbc=(True, True, True)):
    """The same frame as ASE Atoms."""
    from ase import Atoms  # noqa: PLC0415

    symbols = [TYPE_MAP[int(t)] for t in atype.reshape(-1).tolist()]
    return Atoms(
        symbols,
        positions=coord.reshape(-1, 3).detach().cpu().numpy(),
        cell=cell.reshape(3, 3).cpu().numpy(),
        pbc=pbc,
    )


def arrays_of(atoms):
    """ASE Atoms as numpy ``(coord (N, 3), atype (N,), cell (3, 3))``, types in TYPE_MAP order."""
    atype = [TYPE_MAP.index(s) for s in atoms.get_chemical_symbols()]
    return (
        atoms.get_positions(),
        np.array(atype, dtype=np.int64),
        atoms.cell.array.copy(),
    )


def tensors_of(atoms, device=DEVICE):
    """ASE Atoms as ``frame`` returns them (the inverse of ``atoms_of``)."""
    return tuple(torch.tensor(a, device=device).unsqueeze(0) for a in arrays_of(atoms))


def as_slab(atoms, vacuum: float = 20.0):
    """``atoms``, changed in place, as a slab: z open (pbc TTF), the layer moved
    to start ``vacuum / 2`` above z = 0 and the cell's z length set to the
    layer's height plus ``vacuum``."""
    pos = atoms.get_positions()
    pos[:, 2] += vacuum / 2 - pos[:, 2].min()
    cell = atoms.cell.array.copy()
    cell[2, 2] = np.ptp(pos[:, 2]) + vacuum
    atoms.set_positions(pos)
    atoms.set_cell(cell, scale_atoms=False)
    atoms.pbc = (True, True, False)
    return atoms


def as_cluster(atoms, centre: bool = False):
    """``atoms``, changed in place, as a cluster: no periodic axis, no cell.
    ``centre`` first moves the cell's centre to the origin, as a cluster file
    would have it."""
    if centre:
        atoms.positions -= atoms.cell.array.sum(axis=0) / 2
    atoms.set_cell(np.zeros((3, 3)))
    atoms.pbc = False
    return atoms


def engine_batch(
    coord,
    atype,
    cell,
    pbc=(True, True, True),
    total_charge=None,
    r_max: float = R_MAX,
    device=DEVICE,
    **kwargs,
):
    """The frame (tensors or arrays) as a MACE batch for the engine's model;
    ``kwargs`` (heads, head_names, dtype) go to ``to_batch``."""
    atoms = atoms_of(
        torch.as_tensor(coord), torch.as_tensor(atype), torch.as_tensor(cell), pbc
    )
    if total_charge is not None:
        atoms.info["total_charge"] = float(total_charge)
    return to_batch([atoms], r_max=r_max, z_table=Z_TABLE, device=device, **kwargs)


def engine_term(model, cell, pbc=(True, True, True), settings=None):
    """The long-range term the engine evaluates for this system (None without one)."""
    from mace_lr.nvalchemi.model_api import as_engine_model  # noqa: PLC0415

    engine = as_engine_model(model)
    if not engine.has_long_range:
        return None
    cell = cell.reshape(3, 3).detach().cpu().numpy() if torch.is_tensor(cell) else cell
    return engine.long_range_energy_for(np.asarray(cell).reshape(3, 3), pbc, settings)


def serial(
    model,
    coord,
    atype,
    cell,
    pbc=(True, True, True),
    compute_virial: bool = False,
    total_charge: float = 0.0,
):
    """The batched model on the whole frame: the engine's reference.

    Uses the same reciprocal settings the engine derives for this system
    (``engine_term``): the mesh from ``system_mesh`` and, for a slab, the slab
    correction on the real cell.
    """
    coord = torch.as_tensor(np.asarray(coord) if not torch.is_tensor(coord) else coord)
    atype = torch.as_tensor(np.asarray(atype) if not torch.is_tensor(atype) else atype)
    cell = torch.as_tensor(np.asarray(cell) if not torch.is_tensor(cell) else cell)
    m = copy.deepcopy(model)
    term = engine_term(model, cell, pbc)
    if term is not None:
        runtime = {"slab_correction": bool(term.slab_correction)}
        if term.slab_correction:
            # MACE inflates the open-axis cell row for its neighbour list; the
            # training term takes the real length through this setting.
            open_axis = [k for k in range(3) if not pbc[k]][0]
            runtime["slab_open_axis_length"] = float(
                cell.reshape(3, 3)[open_axis].norm()
            )
        if term.method == "pme":
            runtime["mesh_dimensions"] = list(term.mesh_dimensions)
        m.set_long_range(**runtime)
    data = engine_batch(
        coord,
        atype,
        cell,
        pbc,
        total_charge=total_charge,
        r_max=float(model.r_max),
        device=next(model.parameters()).device,
    )
    out = m(data, compute_force=True, compute_virials=compute_virial)
    result = {
        "energy": float(out["energy"][0]),
        "force": out["forces"].detach().cpu().numpy(),
        "atom_energy": out["node_energy"].detach().cpu().numpy(),
    }
    if term is not None:
        result["charge"] = out["charges"].detach().cpu().numpy()
        result["energy_long_range"] = float(out["energy_long_range"][0])
    if compute_virial:
        result["virial"] = out["virials"][0].detach().cpu().numpy()
    return result


# ------------------------------------------------- host-device traffic of a step
def sync_system():
    """The 48-atom box as an MD step hands it over: positions on the device,
    types and cell as numpy."""
    coord, atype, cell = frame_np(n_mol=16, box=14.0)
    return torch.as_tensor(coord, device=DEVICE), atype, cell


def count_syncs(step, *args) -> dict[str, int]:
    """What one ``step(*args)`` after three warm-up calls costs the host:
    device-to-host copies, pageable uploads, synchronisations, and the ops
    that download behind the caller's back (``nonzero``, ``bincount``)."""
    from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

    for _ in range(3):
        step(*args)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step(*args)
    torch.cuda.synchronize()
    names = collections.Counter()
    for e in prof.events():
        n = e.name
        if n.startswith("Memcpy DtoH"):
            names["dtoh"] += 1
        elif n.startswith("Memcpy HtoD") and "Pageable" in n:
            names["pageable_htod"] += 1
        elif n == "cudaStreamSynchronize":
            names["stream_sync"] += 1
        elif n in ("cudaDeviceSynchronize", "aten::nonzero", "aten::bincount"):
            names[n] += 1
    return dict(names)


def assert_downloads(counts, downloads):
    """Exactly ``downloads`` copies back, at most one stream sync each, no
    pageable upload and no ``nonzero`` / ``bincount``."""
    assert counts.get("dtoh", 0) == downloads, counts
    assert counts.get("stream_sync", 0) <= downloads, counts
    assert counts.get("pageable_htod", 0) == 0, counts
    assert "aten::nonzero" not in counts and "aten::bincount" not in counts, counts

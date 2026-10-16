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
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from mace import modules
from mace.tools import AtomicNumberTable

from mace_lr.model import MACELR
from tests.model_utils import base_config

DT = torch.float64
DEVICE = torch.device(
    f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
)
TYPE_MAP = ["H", "O"]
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
    torch.manual_seed(seed)
    config = base_config(
        heads=heads,
        r_max=R_MAX,
        num_interactions=layers,
        z_table=AtomicNumberTable([1, 8]),
        pair_repulsion=True,
        distance_transform="Agnesi",
        **overrides,
    )
    config["avg_num_neighbors"] = 20.0
    if long_range:
        lr = copy.deepcopy(LONG_RANGE if lr_arguments is None else lr_arguments)
        model = MACELR(lr_arguments=lr, **config)
    else:
        model = modules.ScaleShiftMACE(**config)
    model = model.to(device=device, dtype=DT)
    model.eval()
    return model


def frame(n_mol: int = 4, box: float = 10.0, seed: int = 0, device=DEVICE):
    """A periodic water-like box with well-separated molecules: ``(coord (1, N, 3), atype (1, N), cell (1, 3, 3))``."""
    rng = np.random.default_rng(seed)
    coords = []
    for _ in range(n_mol):
        o = rng.uniform(1.0, box - 1.0, size=3)
        coords.append(o)
        coords.append(o + np.array([0.96, 0.0, 0.0]))
        coords.append(o + np.array([-0.24, 0.93, 0.0]))
    coord = torch.tensor(np.array(coords), dtype=DT, device=device).unsqueeze(0)
    atype = torch.tensor([1, 0, 0] * n_mol, dtype=torch.int64, device=device).unsqueeze(
        0
    )
    cell = (torch.eye(3, dtype=DT, device=device) * box).unsqueeze(0)
    return coord, atype, cell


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
    from mace.tools import AtomicNumberTable  # noqa: PLC0415

    from tests.model_utils import to_batch  # noqa: PLC0415

    coord = torch.as_tensor(np.asarray(coord) if not torch.is_tensor(coord) else coord)
    atype = torch.as_tensor(np.asarray(atype) if not torch.is_tensor(atype) else atype)
    cell = torch.as_tensor(np.asarray(cell) if not torch.is_tensor(cell) else cell)
    atoms = atoms_of(coord, atype, cell, pbc)
    atoms.info["total_charge"] = float(total_charge)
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
    device = next(model.parameters()).device
    data = to_batch(
        [atoms],
        r_max=float(model.r_max),
        z_table=AtomicNumberTable([1, 8]),
        device=device,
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

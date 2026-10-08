"""Shared fixtures for the MD-engine tests (``mace_lr.nvalchemi``).

Mirrors deepmd-lr's ``tests/test_joint_model.py`` ``build()`` / ``frame()``
so the ported engine tests change little besides their imports. The model is
a tiny MACELR: one interaction layer (the engine's partitioned path needs
one), r_max 6 Å, ZBL pair repulsion and the Agnesi transform, alpha 0.4,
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

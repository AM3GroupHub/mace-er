"""Helpers for building tiny MACE / MACELR models and MACE batches in tests.

Everything is float64 and small (r_max 4 A, two layers, 16 channels) so the
finite-difference gates are sharp and fast. Systems: random periodic water
boxes, a rocksalt cell, water clusters in vacuum (MACE gives them a dummy
cell and pbc = FFF) and a rocksalt slab (pbc = TTF).
"""

from __future__ import annotations

import itertools

import numpy as np
import torch
from ase import Atoms
from e3nn import o3
from mace import modules
from mace.data import AtomicData, KeySpecification, config_from_atoms
from mace.tools import AtomicNumberTable, torch_geometric

from mace_lr.model import MACELR, LocalResidualInteractionBlock

DT = torch.float64
Z_TABLE = AtomicNumberTable([1, 8, 11, 17])  # H, O, Na, Cl
R_MAX = 4.0


def base_config(
    heads=("Default",),
    r_max: float = R_MAX,
    num_interactions: int = 2,
    channels: int = 16,
    max_L: int = 1,
    use_last_readout_only: bool = False,
    z_table: AtomicNumberTable = Z_TABLE,
    atomic_inter_shift=None,
    local: bool = False,
    avg_num_neighbors: float = 8.0,
    **extra,
) -> dict:
    """ScaleShiftMACE keyword arguments for a tiny model.

    ``local=True`` makes layers 2+ :class:`LocalResidualInteractionBlock`
    (a receptive field of one ``r_max`` at any depth); layer 1 is always
    MACE's residual block.
    """
    heads = list(heads)
    hidden = (
        o3.Irreps(f"{channels}x0e+{channels}x1o")
        if max_L >= 1
        else o3.Irreps(f"{channels}x0e")
    )
    e0 = np.array([[-1.0, -10.0, -0.5, -3.0]] * len(heads))[:, : len(z_table)]
    return dict(
        r_max=r_max,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=LocalResidualInteractionBlock
        if local
        else modules.interaction_classes["RealAgnosticResidualInteractionBlock"],
        interaction_cls_first=modules.interaction_classes[
            "RealAgnosticResidualInteractionBlock"
        ],
        num_interactions=num_interactions,
        num_elements=len(z_table),
        hidden_irreps=hidden,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=e0,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=z_table.zs,
        correlation=3,
        gate=modules.gate_dict["silu"],
        radial_MLP=[32, 32, 32],
        radial_type="bessel",
        heads=heads,
        use_last_readout_only=use_last_readout_only,
        atomic_inter_scale=[1.0] * len(heads),
        atomic_inter_shift=[0.0] * len(heads)
        if atomic_inter_shift is None
        else atomic_inter_shift,
        **extra,
    )


REFERENCE_LR = {"reciprocal": {"alpha": 0.5, "method": "reference", "accuracy": 1e-9}}
PME_LR = {
    "reciprocal": {"alpha": 0.5, "method": "pme", "mesh_dimensions": [24, 24, 24]}
}


def lr_args(
    charge_net: dict,
    heads_enabled: dict | None = None,
    accuracy: float | None = 1e-9,
    **reciprocal,
) -> dict:
    """Long-range arguments: ``charge_net`` on REFERENCE_LR's reciprocal settings.

    ``reciprocal`` overrides or adds reciprocal keys (method, mesh, slab ...),
    ``accuracy=None`` leaves the accuracy to the method's default, and
    ``heads_enabled`` is added when given. The reciprocal block is a new dict
    on every call.
    """
    rec = {**REFERENCE_LR["reciprocal"], "accuracy": accuracy, **reciprocal}
    if accuracy is None:
        del rec["accuracy"]
    args = {"charge_net": charge_net, "reciprocal": rec}
    if heads_enabled is not None:
        args["heads_enabled"] = heads_enabled
    return args


def make_model(
    lr_arguments=None, seed: int = 0, device="cpu", dtype=DT, **config_overrides
) -> MACELR:
    """A tiny MACELR (default long_range: reference method, alpha 0.5)."""
    torch.manual_seed(seed)
    lr_arguments = dict(REFERENCE_LR) if lr_arguments is None else lr_arguments
    model = MACELR(lr_arguments=lr_arguments, **base_config(**config_overrides))
    return model.to(device=device, dtype=dtype)


def make_short_range_model(
    seed: int = 0, device="cpu", dtype=DT, **config_overrides
) -> modules.ScaleShiftMACE:
    torch.manual_seed(seed)
    return modules.ScaleShiftMACE(**base_config(**config_overrides)).to(
        device=device, dtype=dtype
    )


# ------------------------------------------------------------------ systems
def water_box(
    n_molecules: int = 4,
    box: float = 6.0,
    seed: int = 0,
    total_charge: float | None = None,
    margin: float = 0.5,
) -> Atoms:
    """Rigid waters in a periodic cube, each O drawn at least ``margin`` from the faces."""
    rng = np.random.default_rng(seed)
    positions, symbols = [], []
    for _ in range(n_molecules):
        o = rng.uniform(margin, box - margin, size=3)
        positions += [
            o,
            o + np.array([0.96, 0.0, 0.0]),
            o + np.array([-0.24, 0.93, 0.0]),
        ]
        symbols += ["O", "H", "H"]
    atoms = Atoms(
        symbols, positions=np.array(positions), cell=np.eye(3) * box, pbc=True
    )
    if total_charge is not None:
        atoms.info["total_charge"] = total_charge
    return atoms


def water_cluster(
    n_molecules: int = 3,
    seed: int = 0,
    total_charge: float | None = None,
    box: float = 5.0,
) -> Atoms:
    """Molecules in vacuum: no cell, pbc = FFF (MACE inflates a dummy cell)."""
    atoms = water_box(n_molecules, box=box, seed=seed, total_charge=total_charge)
    atoms.set_cell(np.zeros((3, 3)))
    atoms.set_pbc(False)
    return atoms


def rocksalt(
    reps: int = 2, a: float = 2.8, rattle: float = 0.05, seed: int = 0
) -> Atoms:
    rng = np.random.default_rng(seed)
    positions, symbols = [], []
    for s in itertools.product(range(reps), repeat=3):
        for i, j, k in itertools.product(range(2), repeat=3):
            positions.append(
                [(s[0] + i / 2) * a, (s[1] + j / 2) * a, (s[2] + k / 2) * a]
            )
            symbols.append("Na" if (i + j + k) % 2 == 0 else "Cl")
    positions = np.array(positions) + rng.normal(scale=rattle, size=(len(positions), 3))
    return Atoms(symbols, positions=positions, cell=np.eye(3) * (a * reps), pbc=True)


def rocksalt_slab(
    reps: int = 2,
    layers: int = 2,
    a: float = 2.8,
    vacuum_z: float = 30.0,
    rattle: float = 0.05,
    seed: int = 0,
) -> Atoms:
    """Two (001) rocksalt layers with vacuum above: pbc = TTF."""
    rng = np.random.default_rng(seed)
    positions, symbols = [], []
    for sx, sy in itertools.product(range(reps), repeat=2):
        for i, j, k in itertools.product(range(2), range(2), range(layers)):
            positions.append([(sx + i / 2) * a, (sy + j / 2) * a, 5.0 + k * a / 2])
            symbols.append("Na" if (i + j + k) % 2 == 0 else "Cl")
    positions = np.array(positions) + rng.normal(scale=rattle, size=(len(positions), 3))
    atoms = Atoms(
        symbols,
        positions=positions,
        cell=np.diag([a * reps, a * reps, vacuum_z]),
        pbc=[True, True, False],
    )
    return atoms


# ------------------------------------------------------------------ batches
def to_batch(
    atoms_list,
    heads=("Default",),
    head_names=None,
    r_max: float = R_MAX,
    device="cpu",
    dtype=DT,
    z_table=Z_TABLE,
) -> dict:
    """MACE batch dict (what run_train feeds the model) for a list of Atoms."""
    keyspec = KeySpecification.from_defaults()
    heads = list(heads)
    data_list = []
    for i, atoms in enumerate(atoms_list):
        head = head_names[i] if head_names is not None else heads[0]
        config = config_from_atoms(atoms, key_specification=keyspec, head_name=head)
        data_list.append(
            AtomicData.from_config(config, z_table=z_table, cutoff=r_max, heads=heads)
        )
    loader = torch_geometric.dataloader.DataLoader(
        dataset=data_list, batch_size=len(data_list), shuffle=False, drop_last=False
    )
    batch = next(iter(loader)).to(device)
    data = batch.to_dict()
    for key, value in list(data.items()):
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            data[key] = value.to(dtype)
    return data


def strained(data: dict, graph: int, eps: torch.Tensor) -> dict:
    """A copy of ``data`` with graph ``graph``'s positions and cell strained by sym(eps).

    Evaluate the model on it with ``compute_displacement=True`` (and no forces)
    so that ``prepare_graph`` recomputes the edge shifts from the strained cell.
    """
    sym = 0.5 * (eps + eps.T)
    out = dict(data)
    pos = data["positions"].detach().clone()
    cell = data["cell"].detach().view(-1, 3, 3).clone()
    sel = data["batch"] == graph
    pos[sel] = pos[sel] + pos[sel] @ sym
    cell[graph] = cell[graph] + cell[graph] @ sym
    out["positions"] = pos
    out["cell"] = cell.view(-1, 3)
    return out


def energy_only(model, data: dict, **kwargs) -> torch.Tensor:
    return model(data, training=False, compute_force=False, **kwargs)["energy"]


def fd_forces(model, data: dict, atoms=None, h: float = 1e-4) -> torch.Tensor:
    """Central-difference forces for the listed atoms (all if None): -(E(+h)-E(-h))/2h."""
    pos0 = data["positions"].detach().clone()
    atoms = range(pos0.shape[0]) if atoms is None else atoms
    forces = torch.zeros(len(list(atoms)), 3, dtype=pos0.dtype, device=pos0.device)
    for row, i in enumerate(atoms):
        for k in range(3):
            plus, minus = pos0.clone(), pos0.clone()
            plus[i, k] += h
            minus[i, k] -= h
            e_plus = energy_only(model, {**data, "positions": plus}).sum()
            e_minus = energy_only(model, {**data, "positions": minus}).sum()
            forces[row, k] = -(e_plus - e_minus) / (2 * h)
    return forces


def fd_virials(model, data: dict, h: float = 1e-5) -> torch.Tensor:
    """Central-difference -dE/dD per graph, (B, 3, 3) -- MACE's ``virials`` convention."""
    num_graphs = data["cell"].view(-1, 3, 3).shape[0]
    device, dtype = data["positions"].device, data["positions"].dtype
    virials = torch.zeros(num_graphs, 3, 3, dtype=dtype, device=device)
    for g in range(num_graphs):
        for a in range(3):
            for b in range(3):
                eps = torch.zeros(3, 3, dtype=dtype, device=device)
                eps[a, b] = h
                e_plus = energy_only(
                    model, strained(data, g, eps), compute_displacement=True
                )[g]
                e_minus = energy_only(
                    model, strained(data, g, -eps), compute_displacement=True
                )[g]
                virials[g, a, b] = -(e_plus - e_minus) / (2 * h)
    return virials

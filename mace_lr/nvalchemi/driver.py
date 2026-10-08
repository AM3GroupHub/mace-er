# SPDX-License-Identifier: LGPL-3.0-or-later
"""Evaluate a MACE / MACELR model partition by partition and assemble the result.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/nvalchemi/driver.py``);
the partitioning, the gather and the global long-range step are deepmd-lr's,
the model seam is new.

The short-range half is split across partitions; the long-range half is
gathered onto one device. Two things are necessarily global and happen after
the gather: the projection onto the total charge, and the reciprocal sum
(a structure factor over every atom; splitting it across ranks gave 2.0 %
error at 2 ranks and 36.5 % at 8 in deepmd-lr's measurements).

**The model seam.** deepmd-lr captured DeePMD's descriptor features and took
three backward passes per partition. MACE takes the engine's edge vectors
directly (:class:`~mace_lr.nvalchemi.model_api.EngineModel`), so those vectors
-- a differentiable function of the partition's node coordinates and the
strain -- are the only leaf, and one backward per partition gives the
short-range force, the charge-response force and both virials::

    forward every partition  ->  E_sr (owned), raw charges (owned)
    gather raw charges       ->  project to Q, filter, PME     ->  w = dE_lr/dq_raw
    per partition            ->  grad(E_sr.sum() + (raw * w).sum(), [x_nodes, eps])

``response_mode="retain"`` keeps every partition's graph until ``w`` is known;
``"recompute"`` runs the first forward without a graph (charges only) and
recomputes each partition with one before its backward, holding one graph at a
time -- the memory lever for large systems. ``report_terms=True`` takes the
short-range and charge-response parts in two backwards instead, to report them
separately (diagnostics; costs one more backward).

**One hop.** Edges are searched only into owned atoms, the halo is ``r_max``
plus a skin, and an owned atom's energy and raw charge are complete from its
own edges: true for one interaction layer.
:meth:`~mace_lr.nvalchemi.model_api.EngineModel.check_supported` refuses
deeper models on two or more partitions (one partition, the whole periodic
system, takes any depth).

Devices are handled DistMLIP-style: one process, tensors moved with ``.to()``,
no ``torch.distributed``; the same device may be named several times, which is
how partitioning is tested on one GPU.
"""

from __future__ import annotations

import contextlib
import copy
from typing import Any, NamedTuple

import numpy as np
import torch

from mace_lr.fitting.charge import (
    check_charge_filter,
    filter_charges,
    project_to_total_charge,
)
from mace_lr.nvalchemi.born import edge_born_response, screening_factor
from mace_lr.nvalchemi.born_csr import edge_born_response_csr
from mace_lr.nvalchemi.model_api import EngineModel, as_engine_model
from mace_lr.nvalchemi.nlist import GpuNeighborList
from mace_lr.nvalchemi.partition import Partition, partition_system

__all__ = [
    "RESPONSE_MODES",
    "EDGE_PADDINGS",
    "device_replicas",
    "evaluate_partitioned",
    "partition_graph",
    "symmetric_strain",
    "to_numpy",
]

RESPONSE_MODES = ("retain", "recompute")
EDGE_PADDINGS = ("compact", "masked")


class _Launched(NamedTuple):
    """What the launch phase keeps of one partition for the phases after it."""

    part: Partition
    device: torch.device
    energy: torch.Tensor  # owned atoms, attached unless recomputed
    raw: torch.Tensor | None  # owned atoms, attached unless recomputed
    node_coord: torch.Tensor | None
    eps: torch.Tensor | None
    graph: Any


def symmetric_strain(dtype, device) -> tuple[torch.Tensor, torch.Tensor]:
    """A zero strain leaf ``eps`` and ``S = I + sym(eps)``."""
    eps = torch.zeros((3, 3), dtype=dtype, device=device, requires_grad=True)
    strain = torch.eye(3, dtype=dtype, device=device) + 0.5 * (
        eps + eps.transpose(0, 1)
    )
    return eps, strain


def _current_device(device) -> contextlib.AbstractContextManager:
    """Make ``device`` the CUDA current device for the block (cheap, thread-local)."""
    device = torch.device(device)
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def device_replicas(model: EngineModel, devices) -> dict:
    """One model per distinct device; the one already there is used as is."""
    home = next(model.parameters()).device
    replicas = {}
    for device in {torch.device(d) for d in devices}:
        if device == home:
            replicas[device] = model
            continue
        with _current_device(device):
            replicas[device] = copy.deepcopy(model).to(device).eval()
    return replicas


def partition_graph(
    part: Partition,
    coord: Any,
    atype: Any,
    rcut: float,
    device: Any,
    dtype=torch.float64,
    *,
    requires_grad: bool = True,
    strain: torch.Tensor | None = None,
    edge_padding: str = "compact",
    pad_length: float | None = None,
    search: bool = True,
):
    """One partition's graph: every edge into an owned atom (deepmd-lr's routine).

    The search is a :class:`~mace_lr.nvalchemi.nlist.GpuNeighborList`
    cached on the partition. ``edge_padding="compact"`` slices the edges to the
    real ones (one host read); ``"masked"`` keeps the fixed capacity with an
    inert tail at ``pad_length``. ``search=False`` reuses the last search
    (the recompute pass). Returns ``(graph, node_type_flat, node_coord)``,
    ``node_coord`` being the unstrained leaf.
    """
    coord_t = (
        coord
        if isinstance(coord, torch.Tensor)
        else torch.as_tensor(np.asarray(coord, dtype=np.float64))
    )
    v = part.views(device, dtype)
    c = coord_t.detach().to(device=device, dtype=dtype)
    if part.is_whole_system:
        nodes = c
    else:
        nodes = torch.cat(
            [c[v["owned"]] + v["owned_shift"], c[v["ghost"]] + v["shift"]]
        )
    node_coord = nodes.unsqueeze(0).clone().requires_grad_(requires_grad)
    node_type = part.types_on(atype, device).unsqueeze(0)

    nlist = part.neighbor_list_on(device)
    if nlist is None:
        if part.is_whole_system:
            nlist = GpuNeighborList(
                part.n_node,
                rcut,
                device,
                cell=v["cell"],
                pbc=part.periodic,
                float64_vectors=True,
            )
        else:
            nlist = GpuNeighborList(
                part.n_node,
                rcut,
                device,
                cell=None,
                targets=torch.arange(
                    part.n_owned, dtype=torch.int32, device=torch.device(device)
                ),
                float64_vectors=True,
            )
        part.store_neighbor_list(device, nlist)
    if search:
        nlist.search(nodes)
    leaf = node_coord if requires_grad else node_coord.detach()
    if edge_padding == "compact":
        # The count is read once per search; a second graph over the same
        # search (the recompute pass) reuses it.
        graph = nlist.graph(
            leaf, strain, dtype=dtype, compact=True,
            n_real=None if search else getattr(nlist, "_compact_n", None),
        )  # fmt: skip
        nlist._compact_n = graph.edge_index.shape[1]
        graph.destination_order = graph.source_order = None
        graph.destination_row_ptr = graph.source_row_ptr = None
        graph.destination_sorted = False
    else:
        graph = nlist.graph(leaf, strain, dtype=dtype, pad_length=pad_length)
    return graph, node_type.reshape(-1), node_coord


def _forward_one(local: EngineModel, part, graph, node_type):
    out = local.forward_graph(node_type, graph.edge_index, graph.edge_vec)
    energy = out["energy"][: part.n_owned]
    raw = None if out["charge_raw"] is None else out["charge_raw"][: part.n_owned]
    return energy, raw


def evaluate_partitioned(
    model: Any,
    coord: Any,
    atype: Any,
    cell: Any,
    n_partitions: int = 1,
    devices: list[Any] | None = None,
    pbc=(True, True, True),
    dtype=torch.float64,
    partitions: list[Partition] | None = None,
    replicas: dict | None = None,
    compute_virial: bool = False,
    total_charge: float = 0.0,
    compute_born: bool = False,
    eps_inf: float = 1.0,
    long_range_energy: Any = None,
    charge_filter: tuple[float, float] | None = None,
    edge_padding: str = "compact",
    response_mode: str = "retain",
    report_terms: bool = False,
    total_charge_device: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run ``model`` over spatial partitions and assemble the global result.

    ``model`` is a MACE / MACELR model or an
    :class:`~mace_lr.nvalchemi.model_api.EngineModel`. Everything is assembled
    on the first device and returned there as tensors (``energy``, ``force``,
    ``atom_energy``; with a long-range model also ``charge``,
    ``energy_short_range``, ``energy_long_range``, ``atom_energy_short_range``,
    ``atom_energy_long_range``, ``force_long_range``, ``dE_dq``; with
    ``compute_virial`` ``virial`` and ``virial_long_range``; with
    ``report_terms`` ``force_short_range``, ``force_charge_response``,
    ``virial_short_range``, ``virial_charge_response``; with ``compute_born``
    ``born_charge``). ``long_range_energy`` is the system's term
    (``model.long_range_energy_for(cell, pbc)``), required for a long-range
    model. ``charge`` and ``born_charge`` are reported times
    ``sqrt(eps_inf)``; energies and forces use the model's own charges.
    """
    model = as_engine_model(model)
    if response_mode not in RESPONSE_MODES:
        raise ValueError(f"response_mode must be one of {RESPONSE_MODES}")
    if edge_padding not in EDGE_PADDINGS:
        raise ValueError(f"edge_padding must be one of {EDGE_PADDINGS}")
    charge_filter = check_charge_filter(charge_filter)
    if charge_filter is not None and compute_born:
        raise NotImplementedError(
            "charge_filter cannot be combined with Born charges (compute_born or an "
            "efield) yet: the Born tensor is built from the unfiltered charges"
        )
    rcut = model.get_rcut()
    pad_length = 2.0 * rcut
    if edge_padding == "masked" and not model.padding_is_inert:
        raise ValueError(
            "edge_padding='masked' needs edges beyond r_max to be inert; this "
            "model's non-linear interaction block (apply_cutoff=True) leaks. Use "
            "edge_padding='compact'."
        )
    long_range = model.has_long_range
    if long_range and long_range_energy is None:
        raise ValueError(
            "a long-range model needs the system's term: "
            "long_range_energy=model.long_range_energy_for(cell, pbc)"
        )
    if compute_born and not long_range:
        raise ValueError("Born charges need a long-range model (one with charges)")

    parts = partitions
    if parts is None:
        host = (
            coord.detach().cpu().numpy()
            if isinstance(coord, torch.Tensor)
            else np.asarray(coord, dtype=np.float64)
        )
        parts = partition_system(host, cell, rcut, n_partitions, pbc)
    model.check_supported(
        len(parts) if not parts[0].is_whole_system else 1, compute_born
    )
    if devices is None:
        devices = [next(model.parameters()).device] * len(parts)
    if len(devices) != len(parts):
        raise ValueError(
            f"{len(devices)} devices for {len(parts)} partitions; pass one device "
            "per partition (repeats are allowed)"
        )
    if replicas is None:
        replicas = device_replicas(model, devices)

    home = torch.device(devices[0])
    coord_t = (
        coord.detach().to(device=home, dtype=dtype)
        if isinstance(coord, torch.Tensor)
        else torch.as_tensor(
            np.asarray(coord, dtype=np.float64), dtype=dtype, device=home
        )
    )
    n_atoms = coord_t.shape[0]
    force = torch.zeros((n_atoms, 3), dtype=dtype, device=home)
    atom_energy = torch.zeros(n_atoms, dtype=dtype, device=home)
    raw_charge = torch.zeros(n_atoms, dtype=dtype, device=home) if long_range else None
    virial = torch.zeros((3, 3), dtype=dtype, device=home) if compute_virial else None
    coord_on = {}
    for device in devices:
        dev = torch.device(device)
        if dev not in coord_on:
            with _current_device(dev):
                coord_on[dev] = coord_t.to(device=dev, dtype=dtype)

    recompute = long_range and response_mode == "recompute"

    def build(part, device, *, search: bool, grad: bool):
        eps = strain = None
        if grad and compute_virial:
            eps, strain = symmetric_strain(dtype, device)
        graph, node_type, node_coord = partition_graph(
            part,
            coord_on[torch.device(device)],
            atype,
            rcut,
            device,
            dtype,
            requires_grad=grad,
            strain=strain,
            edge_padding=edge_padding,
            pad_length=pad_length,
            search=search,
        )
        return graph, node_type, node_coord, eps

    def scatter_backward(part, node_coord, eps, scalar, *, retain: bool = False):
        """Force (all nodes, ghosts to their owners) and virial from one scalar."""
        targets = [node_coord] if eps is None else [node_coord, eps]
        grads = torch.autograd.grad(scalar, targets, retain_graph=retain)
        f = torch.zeros((n_atoms, 3), dtype=dtype, device=home)
        node_f = -grads[0].reshape(part.n_node, 3).detach().to(home, dtype)
        if part.is_whole_system:
            f.copy_(node_f)
        else:
            f.index_add_(0, part.views(home, dtype)["ids"], node_f)
        w = None if eps is None else -grads[1].reshape(3, 3).detach().to(home, dtype)
        return f, w

    # ---- launch phase: every partition's forward, no host reads ------------
    launched: list[_Launched] = []
    for part, device in zip(parts, devices, strict=True):
        device = torch.device(device)
        with _current_device(device):
            local = replicas[device]
            graph, node_type, node_coord, eps = build(
                part, device, search=True, grad=not recompute
            )
            if recompute:
                with torch.no_grad():
                    energy, raw = _forward_one(local, part, graph, node_type)
                launched.append(_Launched(part, device, energy, raw, None, None, None))
                continue
            energy, raw = _forward_one(local, part, graph, node_type)
            if not long_range:
                # Short range only: the backward can run now and free the graph.
                f, w = scatter_backward(part, node_coord, eps, energy.sum())
                force += f
                if compute_virial:
                    virial += w
            launched.append(
                _Launched(part, device, energy, raw, node_coord, eps, graph)
            )

    # ---- gather phase -------------------------------------------------------
    for item in launched:
        part = item.part
        per_atom = item.energy.detach().to(home, dtype)
        if part.is_whole_system:
            atom_energy.copy_(per_atom)
            if long_range:
                raw_charge.copy_(item.raw.detach().to(home, dtype))
            continue
        owned = part.views(home, dtype)["owned"]
        atom_energy.index_add_(0, owned, per_atom)
        if long_range:
            raw_charge.index_copy_(0, owned, item.raw.detach().to(home, dtype))

    energy = atom_energy.sum()
    result: dict[str, Any] = {
        "energy": energy,
        "force": force,
        "atom_energy": atom_energy,
    }
    if not long_range:
        if compute_virial:
            result["virial"] = virial
            result["virial_short_range"] = virial.clone()
        return result

    result["energy_short_range"] = energy
    result.update(
        _long_range_global(
            coord_t,
            cell,
            raw_charge,
            home,
            dtype,
            compute_virial=compute_virial,
            total_charge=total_charge
            if total_charge_device is None
            else total_charge_device,
            term=long_range_energy,
            charge_filter=charge_filter,
        )
    )
    dE_dq = result["dE_dq"]

    # ---- Born (before the backward that frees the graphs) -------------------
    born = None
    if compute_born:
        born = torch.zeros((n_atoms, 3, 3), dtype=dtype, device=home)
        for item in launched:
            part = item.part
            with _current_device(item.device):
                graph, raw = item.graph, item.raw
                if recompute:
                    local = replicas[item.device]
                    graph, node_type, _nc, _eps = build(
                        part, item.device, search=False, grad=True
                    )
                    _e, raw = _forward_one(local, part, graph, node_type)
                (g,) = torch.autograd.grad(raw.sum(), graph.edge_vec, retain_graph=True)
                vec = graph.edge_vec.detach()
                if (
                    graph.source_order is not None
                    and g.dtype == torch.float32
                    and vec.dtype == torch.float32
                ):
                    node = edge_born_response_csr(
                        g,
                        vec,
                        graph.destination_row_ptr,
                        graph.source_order,
                        graph.source_row_ptr,
                        part.n_node,
                    )
                else:
                    node = edge_born_response(
                        g.to(torch.float64),
                        vec.to(torch.float64),
                        graph.edge_index,
                        graph.edge_mask,
                        part.n_node,
                    )
            node = node.reshape(part.n_node, 3, 3).detach().to(home, dtype)
            if part.is_whole_system:
                born += node
            else:
                born.index_add_(0, part.views(home, dtype)["ids"], node)
        eye = torch.eye(3, dtype=dtype, device=home)
        born = born + result["charge"].reshape(-1, 1, 1) * eye
        result["born_charge"] = born * screening_factor(eps_inf)

    # ---- one backward per partition ----------------------------------------
    sr_force = torch.zeros_like(force) if report_terms else None
    sr_virial = (
        torch.zeros((3, 3), dtype=dtype, device=home)
        if report_terms and compute_virial
        else None
    )
    response_force = torch.zeros_like(force) if report_terms else None
    response_virial = (
        torch.zeros((3, 3), dtype=dtype, device=home)
        if report_terms and compute_virial
        else None
    )
    for item in launched:
        part = item.part
        with _current_device(item.device):
            energy_p, raw, node_coord, eps = (
                item.energy,
                item.raw,
                item.node_coord,
                item.eps,
            )
            if recompute:
                local = replicas[item.device]
                graph, node_type, node_coord, eps = build(
                    part, item.device, search=False, grad=True
                )
                energy_p, raw = _forward_one(local, part, graph, node_type)
            weights = dE_dq[part.views(home, dtype)["owned"]].to(
                device=raw.device, dtype=raw.dtype
            )
            if report_terms:
                f1, w1 = scatter_backward(
                    part, node_coord, eps, energy_p.sum(), retain=True
                )
                f2, w2 = scatter_backward(part, node_coord, eps, (raw * weights).sum())
                sr_force += f1
                response_force += f2
                force += f1 + f2
                if compute_virial:
                    sr_virial += w1
                    response_virial += w2
                    virial += w1 + w2
            else:
                f, w = scatter_backward(
                    part, node_coord, eps, energy_p.sum() + (raw * weights).sum()
                )
                force += f
                if compute_virial:
                    virial += w

    result["force"] = force + result["force_long_range"]
    result["atom_energy_short_range"] = atom_energy
    result["atom_energy"] = atom_energy + result["atom_energy_long_range"]
    result["energy"] = result["energy_short_range"] + result["energy_long_range"]
    if report_terms:
        result["force_short_range"] = sr_force
        result["force_charge_response"] = response_force
    if compute_virial:
        result["virial"] = virial + result["virial_long_range"]
        if report_terms:
            result["virial_short_range"] = sr_virial
            result["virial_charge_response"] = response_virial
    factor = screening_factor(eps_inf)
    if factor != 1.0:
        result["charge"] = result["charge"] * factor
    return result


def _long_range_global(
    coord,
    cell,
    raw_charge,
    device,
    dtype,
    compute_virial: bool = False,
    *,
    total_charge: Any = 0.0,
    term,
    charge_filter=None,
) -> dict:
    """Project the charges, filter, evaluate the reciprocal sum (deepmd-lr's routine).

    Returns the direct force ``-dE/dr`` at fixed charge and ``dE/dq_raw``
    (through the projection and the filter), which the per-partition backward
    turns into the charge-response force.
    """
    n_atoms = coord.shape[0]
    coord_t = coord.detach().reshape(1, n_atoms, 3).clone().requires_grad_(True)
    cell_t = torch.as_tensor(
        cell if isinstance(cell, torch.Tensor) else np.asarray(cell),
        dtype=dtype,
        device=device,
    ).reshape(1, 3, 3)
    charge_t = raw_charge.detach().reshape(n_atoms).clone().requires_grad_(True)

    eps = None
    if compute_virial:
        eps, strain = symmetric_strain(dtype, device)
        transform = strain.transpose(-1, -2).unsqueeze(0)
        coord_in = torch.bmm(coord_t, transform)
        cell_in = torch.bmm(cell_t, transform)
    else:
        coord_in, cell_in = coord_t, cell_t

    batch = torch.zeros(n_atoms, dtype=torch.int64, device=device)
    q_total = (
        total_charge.reshape(1).to(dtype)
        if isinstance(total_charge, torch.Tensor)
        else torch.full((1,), float(total_charge), dtype=dtype, device=device)
    )
    charge = project_to_total_charge(charge_t, batch, q_total, 1)
    if charge_filter is not None:
        charge = filter_charges(charge, batch, q_total, 1, charge_filter)
    atom_energy = term(coord_in, charge.reshape(1, n_atoms), cell_in)
    total = atom_energy.sum()
    targets = [coord_t, charge_t] if eps is None else [coord_t, charge_t, eps]
    grads = torch.autograd.grad(total, targets)
    out = {
        "charge": charge.detach(),
        "energy_long_range": total.detach(),
        "atom_energy_long_range": atom_energy.reshape(-1).detach(),
        "force_long_range": -grads[0].reshape(n_atoms, 3).detach(),
        "dE_dq": grads[1].reshape(-1).detach(),
    }
    if eps is not None:
        out["virial_long_range"] = -grads[2].reshape(3, 3).detach()
    return out


def to_numpy(result: dict) -> dict:
    """A result dict on the host: arrays as numpy, 0-d tensors as floats."""
    return {key: _to_host(value) for key, value in result.items()}


def _to_host(value):
    if not isinstance(value, torch.Tensor):
        return value
    value = value.detach()
    return float(value) if value.ndim == 0 else value.cpu().numpy()

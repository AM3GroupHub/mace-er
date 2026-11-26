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

**The model seam.** MACE takes the engine's edge vectors directly
(:class:`~mace_lr.nvalchemi.model_api.EngineModel`), so those vectors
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
own edges: true when ``receptive_hops == 1`` (one interaction layer, or
``LocalResidualInteractionBlock`` for layers 2+).
:meth:`~mace_lr.nvalchemi.model_api.EngineModel.check_supported` refuses
models that see further on any partition with a halo; one partition, the
whole system without a halo (as the evaluator runs it on one device), takes
any depth.

Devices are handled DistMLIP-style: one process, tensors moved with ``.to()``,
no ``torch.distributed``; the same device may be named several times, which is
how partitioning is tested on one GPU.
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import torch

from mace_lr.fitting.charge import (
    check_charge_filter,
    filter_charges,
    project_to_total_charge,
)
from mace_lr.model.born import BORN_FORMS
from mace_lr.nvalchemi.born import (
    edge_born_response,
    edge_moment_response,
    screening_factor,
)
from mace_lr.nvalchemi.model_api import EngineModel, as_engine_model
from mace_lr.nvalchemi.nlist import GpuNeighborList
from mace_lr.nvalchemi.partition import Partition, partition_system, whole_system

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


def _as_tensor(value: Any, device, dtype=torch.float64) -> torch.Tensor:
    """``value``, a tensor or anything ``np.asarray`` takes, as a detached
    ``dtype`` tensor on ``device``."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=dtype)
    return torch.as_tensor(
        np.asarray(value, dtype=np.float64), dtype=dtype, device=device
    )


def _check_options(model: EngineModel, edge_padding: str, response_mode: str) -> None:
    """Refuse an unknown edge layout or response mode, and the masked layout
    for a model whose padding edges would not be inert."""
    if edge_padding not in EDGE_PADDINGS:
        raise ValueError(
            f"edge_padding must be one of {EDGE_PADDINGS}, got {edge_padding!r}"
        )
    if response_mode not in RESPONSE_MODES:
        raise ValueError(
            f"response_mode must be one of {RESPONSE_MODES}, got {response_mode!r}"
        )
    if edge_padding == "masked" and not model.padding_is_inert:
        raise ValueError(
            "edge_padding='masked' needs edges beyond r_max to be inert, which "
            "this model's interaction block does not guarantee; use 'compact'"
        )


def _indexed_device(device) -> str:
    """``"cuda"`` -> ``"cuda:<current>"``; anything else unchanged."""
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return str(d)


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
    for device in {torch.device(_indexed_device(d)) for d in devices}:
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
    device = _indexed_device(device)
    v = part.views(device, dtype)
    c = _as_tensor(coord, device, dtype)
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
            # A cluster (no periodic axis) has no cell to search: the list
            # then boxes the atoms itself (their bounding box plus a margin,
            # fixed at the first search; an atom that later leaves it is
            # clamped into an edge cell, which keeps the search complete).
            nlist = GpuNeighborList(
                part.n_node,
                rcut,
                device,
                cell=v["cell"] if any(part.periodic) else None,
                pbc=part.periodic,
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
            )
        part.store_neighbor_list(device, nlist)
    if search:
        nlist.search(nodes)
    leaf = node_coord if requires_grad else node_coord.detach()
    if edge_padding == "compact":
        graph = nlist.graph(leaf, strain, dtype=dtype, compact=True)
    else:
        graph = nlist.graph(leaf, strain, dtype=dtype, pad_length=pad_length)
    return graph, node_type.reshape(-1), node_coord


def _forward_one(local: EngineModel, part, graph, node_type):
    out = local.forward_graph(node_type, graph.edge_index, graph.edge_vec)
    energy = out["energy"][: part.n_owned]
    raw = None if out["charge_raw"] is None else out["charge_raw"][: part.n_owned]
    return energy, raw


@dataclass
class _Sum:
    """A force and, with the virial, a virial, summed over partitions in place."""

    force: torch.Tensor
    virial: torch.Tensor | None

    def add(self, force: torch.Tensor, virial: torch.Tensor | None) -> None:
        self.force += force
        if self.virial is not None:
            self.virial += virial

    def zeros_like(self) -> _Sum:
        return _Sum(
            torch.zeros_like(self.force),
            None if self.virial is None else torch.zeros_like(self.virial),
        )


@dataclass
class _Run:
    """One call of :func:`evaluate_partitioned`: the partitions on their
    devices, the coordinates on every device, and the sums on the first."""

    parts: list[Partition]
    devices: list[Any]
    replicas: dict
    atype: Any
    rcut: float
    dtype: torch.dtype
    home: torch.device
    coord: torch.Tensor  # on `home`
    coord_on: dict
    compute_virial: bool
    edge_padding: str
    recompute: bool
    total: _Sum
    atom_energy: torch.Tensor
    raw_charge: torch.Tensor | None

    @property
    def n_atoms(self) -> int:
        return self.coord.shape[0]

    def build(self, part: Partition, device: torch.device, *, search: bool, grad: bool):
        """One partition's graph (:func:`partition_graph`) and, when it is
        differentiated with the virial wanted, the strain leaf ``eps``."""
        eps = strain = None
        if grad and self.compute_virial:
            eps, strain = symmetric_strain(self.dtype, device)
        graph, node_type, node_coord = partition_graph(
            part,
            self.coord_on[torch.device(device)],
            self.atype,
            self.rcut,
            device,
            self.dtype,
            requires_grad=grad,
            strain=strain,
            edge_padding=self.edge_padding,
            pad_length=2.0 * self.rcut,
            search=search,
        )
        return graph, node_type, node_coord, eps

    def recomputed(self, item: _Launched) -> _Launched:
        """``item`` again, now with a graph, over its partition's last search:
        the recompute mode's forward before a Born term or a backward."""
        graph, node_type, node_coord, eps = self.build(
            item.part, item.device, search=False, grad=True
        )
        energy, raw = _forward_one(
            self.replicas[item.device], item.part, graph, node_type
        )
        return _Launched(item.part, item.device, energy, raw, node_coord, eps, graph)

    def scatter_backward(self, part, node_coord, eps, scalar, *, retain=False):
        """Force (all nodes, ghosts to their owners) and virial from one scalar."""
        targets = [node_coord] if eps is None else [node_coord, eps]
        grads = torch.autograd.grad(scalar, targets, retain_graph=retain)
        f = torch.zeros((self.n_atoms, 3), dtype=self.dtype, device=self.home)
        node_f = -grads[0].reshape(part.n_node, 3).detach().to(self.home, self.dtype)
        if part.is_whole_system:
            f.copy_(node_f)
        else:
            f.index_add_(0, part.views(self.home, self.dtype)["ids"], node_f)
        if eps is None:
            return f, None
        return f, -grads[1].reshape(3, 3).detach().to(self.home, self.dtype)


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
    born_sum_rule: bool = True,
    born_form: str = "pair",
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
    ``born_charge``'s charge part is in ``born_form`` (:mod:`mace_lr.nvalchemi.born`),
    as :func:`mace_lr.model.born.born_charges_reference` takes it: the pair
    form (B) by default since 2026-11-24, ``"moment"`` for the local
    ``∂P/∂r`` (form (A)). With ``born_sum_rule`` (default) its mean is
    shifted so that ``Σ_i Z_i = Q I``. The shift is round-off for the pair
    form. It is a correction for the moment form, which leaves the
    projection's moment out along every axis and breaks the rule by about
    1e-3 e per atom (docs/multipoles.md).
    """
    if born_form not in BORN_FORMS:
        raise ValueError(f"born_form must be one of {BORN_FORMS}, got {born_form!r}")
    model, charge_filter, long_range = _validated(
        model, charge_filter, compute_born, long_range_energy, edge_padding,
        response_mode,
    )  # fmt: skip
    run = _prepared(
        model, coord, atype, cell, n_partitions, devices, pbc, dtype, partitions,
        replicas, compute_virial=compute_virial, compute_born=compute_born,
        long_range=long_range, edge_padding=edge_padding,
        recompute=long_range and response_mode == "recompute",
    )  # fmt: skip
    launched = _launch(run, long_range)
    _gather(run, launched)

    energy = run.atom_energy.sum()
    result: dict[str, Any] = {
        "energy": energy,
        "force": run.total.force,
        "atom_energy": run.atom_energy,
    }
    if not long_range:
        if compute_virial:
            result["virial"] = run.total.virial
            result["virial_short_range"] = run.total.virial.clone()
        return result

    result["energy_short_range"] = energy
    result.update(
        _long_range_global(
            run.coord,
            cell,
            run.raw_charge,
            run.home,
            dtype,
            compute_virial=compute_virial,
            total_charge=total_charge
            if total_charge_device is None
            else total_charge_device,
            term=long_range_energy,
            charge_filter=charge_filter,
        )
    )
    if compute_born:
        born = _born(run, launched, result["charge"], born_sum_rule, born_form)
        result["born_charge"] = born * screening_factor(eps_inf)
    terms = _backward(run, launched, result["dE_dq"], report_terms)
    return _assembled(result, run, terms, eps_inf)


def _validated(
    model, charge_filter, compute_born, long_range_energy, edge_padding, response_mode
):
    """The engine model, the checked charge filter and whether the model is
    long-ranged; what the call cannot do is refused."""
    model = as_engine_model(model)
    _check_options(model, edge_padding, response_mode)
    charge_filter = check_charge_filter(charge_filter)
    if charge_filter is not None and compute_born:
        raise NotImplementedError(
            "charge_filter cannot be combined with Born charges (compute_born or an "
            "efield) yet: the Born tensor is built from the unfiltered charges"
        )
    long_range = model.has_long_range
    if long_range and long_range_energy is None:
        raise ValueError(
            "a long-range model needs the system's term: "
            "long_range_energy=model.long_range_energy_for(cell, pbc)"
        )
    if compute_born and not long_range:
        raise ValueError(
            f"Born charges need the charge head, but {model.no_long_range_reason}"
        )
    return model, charge_filter, long_range


def _prepared(
    model: EngineModel,
    coord,
    atype,
    cell,
    n_partitions: int,
    devices,
    pbc,
    dtype,
    partitions,
    replicas,
    *,
    compute_virial: bool,
    compute_born: bool,
    long_range: bool,
    edge_padding: str,
    recompute: bool,
) -> _Run:
    """The partitions (those given, or a decomposition of ``coord``) on their
    devices and replicas, the coordinates on every device, the zeroed sums."""
    rcut = model.get_rcut()
    parts = partitions
    if parts is None:
        host = _as_tensor(coord, "cpu").numpy()
        if n_partitions == 1:
            # The whole system, as the evaluator runs it on one device: no
            # halo, so every edge of a model of any depth is there.
            cell_host = _as_tensor(cell, "cpu").numpy().reshape(3, 3)
            parts = [whole_system(host.shape[0], pbc, cell_host)]
        else:
            parts = partition_system(host, cell, rcut, n_partitions, pbc)
    # A halo of one r_max is incomplete for a model that sees further, even
    # when it surrounds the only partition.
    halo = not parts[0].is_whole_system
    model.check_supported(max(len(parts), 2) if halo else 1, compute_born)
    if devices is None:
        devices = [next(model.parameters()).device] * len(parts)
    devices = [_indexed_device(d) for d in devices]
    if len(devices) != len(parts):
        raise ValueError(
            f"{len(devices)} devices for {len(parts)} partitions; pass one device "
            "per partition (repeats are allowed)"
        )
    if replicas is None:
        replicas = device_replicas(model, devices)

    home = torch.device(devices[0])
    coord_t = _as_tensor(coord, home, dtype)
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
    return _Run(
        parts=parts,
        devices=devices,
        replicas=replicas,
        atype=atype,
        rcut=rcut,
        dtype=dtype,
        home=home,
        coord=coord_t,
        coord_on=coord_on,
        compute_virial=compute_virial,
        edge_padding=edge_padding,
        recompute=recompute,
        total=_Sum(force, virial),
        atom_energy=atom_energy,
        raw_charge=raw_charge,
    )


def _launch(run: _Run, long_range: bool) -> list[_Launched]:
    """Every partition's forward, with no host reads; for a short-range model
    its backward too, which frees the graph."""
    launched: list[_Launched] = []
    for part, device in zip(run.parts, run.devices, strict=True):
        device = torch.device(device)
        with _current_device(device):
            local = run.replicas[device]
            graph, node_type, node_coord, eps = run.build(
                part, device, search=True, grad=not run.recompute
            )
            if run.recompute:
                with torch.no_grad():
                    energy, raw = _forward_one(local, part, graph, node_type)
                launched.append(_Launched(part, device, energy, raw, None, None, None))
                continue
            energy, raw = _forward_one(local, part, graph, node_type)
            if not long_range:
                f, w = run.scatter_backward(part, node_coord, eps, energy.sum())
                run.total.add(f, w)
            launched.append(
                _Launched(part, device, energy, raw, node_coord, eps, graph)
            )
    return launched


def _gather(run: _Run, launched: list[_Launched]) -> None:
    """The owned atoms' energies and raw charges onto the first device."""
    home, dtype = run.home, run.dtype
    for item in launched:
        part = item.part
        per_atom = item.energy.detach().to(home, dtype)
        if part.is_whole_system:
            run.atom_energy.copy_(per_atom)
            if run.raw_charge is not None:
                run.raw_charge.copy_(item.raw.detach().to(home, dtype))
            continue
        owned = part.views(home, dtype)["owned"]
        run.atom_energy.index_add_(0, owned, per_atom)
        if run.raw_charge is not None:
            run.raw_charge.index_copy_(0, owned, item.raw.detach().to(home, dtype))


def _born(
    run: _Run,
    launched: list[_Launched],
    charge: torch.Tensor,
    sum_rule: bool,
    form: str = "pair",
) -> torch.Tensor:
    """The Born tensors' charge part in ``form``, unscreened: ``q delta`` plus one
    VJP of every partition's raw charges, assembled per edge
    (:func:`~mace_lr.nvalchemi.born.edge_born_response` for the pair form,
    :func:`~mace_lr.nvalchemi.born.edge_moment_response` for ``∂P/∂r``),
    taken before the backward frees the graphs, with ghost shares returned to
    their owners; then, with ``sum_rule``, the mean shift to ``Σ Z = Q I``."""
    assemble = edge_born_response if form == "pair" else edge_moment_response
    born = torch.zeros((run.n_atoms, 3, 3), dtype=run.dtype, device=run.home)
    for item in launched:
        part = item.part
        with _current_device(item.device):
            if run.recompute:
                item = run.recomputed(item)
            graph = item.graph
            (g,) = torch.autograd.grad(
                item.raw.sum(), graph.edge_vec, retain_graph=True
            )
            node = assemble(
                g.to(torch.float64),
                graph.edge_vec.detach().to(torch.float64),
                graph.edge_index,
                graph.edge_mask,
                part.n_node,
            )
        node = node.reshape(part.n_node, 3, 3).detach().to(run.home, run.dtype)
        if part.is_whole_system:
            born += node
        else:
            born.index_add_(0, part.views(run.home, run.dtype)["ids"], node)
    eye = torch.eye(3, dtype=run.dtype, device=run.home)
    born = born + charge.reshape(-1, 1, 1) * eye
    if sum_rule:
        born = born - (born.sum(0) - charge.sum() * eye) / run.n_atoms
    return born


def _backward(
    run: _Run, launched: list[_Launched], dE_dq: torch.Tensor, report_terms: bool
) -> tuple[_Sum, _Sum] | None:
    """One backward per partition, of ``E_sr + raw . dE/dq_raw``, into
    ``run.total``. With ``report_terms`` the short-range and charge-response
    parts are taken in two backwards and also returned apart."""
    terms = (run.total.zeros_like(), run.total.zeros_like()) if report_terms else None
    for item in launched:
        part = item.part
        with _current_device(item.device):
            if run.recompute:
                item = run.recomputed(item)
            node_coord, eps, raw = item.node_coord, item.eps, item.raw
            weights = dE_dq[part.views(run.home, run.dtype)["owned"]].to(
                device=raw.device, dtype=raw.dtype
            )
            if terms is not None:
                f1, w1 = run.scatter_backward(
                    part, node_coord, eps, item.energy.sum(), retain=True
                )
                f2, w2 = run.scatter_backward(
                    part, node_coord, eps, (raw * weights).sum()
                )
                terms[0].add(f1, w1)
                terms[1].add(f2, w2)
                run.total.add(f1 + f2, None if w1 is None else w1 + w2)
            else:
                f, w = run.scatter_backward(
                    part, node_coord, eps, item.energy.sum() + (raw * weights).sum()
                )
                run.total.add(f, w)
    return terms


def _assembled(
    result: dict, run: _Run, terms: tuple[_Sum, _Sum] | None, eps_inf: float
) -> dict:
    """``result`` with the short-range sums and the long-range term added up,
    the reported parts, and the charges screened."""
    result["force"] = run.total.force + result["force_long_range"]
    result["atom_energy_short_range"] = run.atom_energy
    result["atom_energy"] = run.atom_energy + result["atom_energy_long_range"]
    result["energy"] = result["energy_short_range"] + result["energy_long_range"]
    if terms is not None:
        result["force_short_range"] = terms[0].force
        result["force_charge_response"] = terms[1].force
    if run.compute_virial:
        result["virial"] = run.total.virial + result["virial_long_range"]
        if terms is not None:
            result["virial_short_range"] = terms[0].virial
            result["virial_charge_response"] = terms[1].virial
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

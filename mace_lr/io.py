"""Loading models and turning structures into MACE batches.

Shared by the command-line tools, the MD engine and the tests, so every entry
point loads a model the same way: with ``mace_lr`` imported (which registers
MACELR for unpickling), ``.to(device)`` after ``torch.load`` (``map_location``
leaves e3nn's compiled constants on the saving device), and a pickled
cuEquivariance model rebuilt from its weights (it does not survive pickling).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch
from mace import data
from mace.tools import torch_geometric, utils

from mace_lr.cueq import as_requested, rebuild
from mace_lr.gpu_graph import properties_of, resolve_neighbor_list

__all__ = ["data_loader", "load_model", "resolve_total_charge_key"]


def resolve_total_charge_key(info: Mapping[str, Any]) -> str:
    """Resolve ASE's total-charge aliases, rejecting conflicting values."""
    if "charge" in info and "total_charge" in info:
        if float(info["charge"]) != float(info["total_charge"]):
            raise ValueError(
                f"atoms.info carries charge={info['charge']} and "
                f"total_charge={info['total_charge']}; they disagree."
            )
    return "total_charge" if "total_charge" in info else "charge"


def load_model(
    path: str,
    device: Any = "cuda",
    dtype: str | None = None,
    enable_cueq: bool | None = None,
) -> torch.nn.Module:
    """A ``.model`` file on ``device``, in eval mode, gradients off.

    ``dtype`` (``"float32"``/``"float64"``) casts it; ``enable_cueq`` converts
    it to cuEquivariance kernels, by default on a CUDA device when they are
    installed (:func:`mace_lr.cueq.wanted`).
    """
    model = torch.load(str(path), map_location=device, weights_only=False).to(device)
    if dtype is not None:
        saved = next(model.parameters()).dtype
        if saved != getattr(torch, dtype):
            logging.warning(f"{path} holds a {saved} model; converting it to {dtype}.")
        model = model.to(getattr(torch, dtype))
    model = as_requested(rebuild(model, device=device), enable_cueq, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval()


class DeviceLoader:
    """``data_loader``'s batches built on the GPU, one batch at a time.

    Each batch is MACE's ``Batch`` of ``batch_size`` structures, already on
    the device (``.to(device)`` is a no-op), from :class:`mace_lr.gpu_graph.GpuGraph`;
    one neighbour list serves every structure and is rebuilt only when the
    atom count or the periodic axes change.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        atoms_list: Sequence,
        keyspec: data.KeySpecification,
        head_name: str,
        batch_size: int,
        device: Any,
    ) -> None:
        from mace_lr.gpu_graph import GpuGraph

        self.atoms_list = atoms_list
        self.keyspec = keyspec
        self.head_name = head_name
        self.batch_size = int(batch_size)
        heads = getattr(model, "heads", None) or ["Default"]
        self.graph = GpuGraph(
            [int(z) for z in model.atomic_numbers], float(model.r_max), heads, device
        )

    def __len__(self) -> int:
        return math.ceil(len(self.atoms_list) / self.batch_size)

    def __iter__(self) -> Iterator:
        for start in range(0, len(self.atoms_list), self.batch_size):
            chunk = self.atoms_list[start : start + self.batch_size]
            properties = [
                properties_of(a, self.keyspec.info_keys, self.keyspec.arrays_keys)
                for a in chunk
            ]
            yield self.graph.batch(chunk, self.head_name, properties)


def data_loader(
    model: torch.nn.Module,
    atoms_list: list,
    *,
    head: str | None = None,
    total_charge_key: str = "total_charge",
    charges_key: str | None = None,
    batch_size: int = 8,
    device: Any = None,
    neighbor_list: str = "cpu",
):
    """MACE batches of ``atoms_list`` for ``model`` (its cutoff, elements, heads).

    The total charge is read from ``atoms.info[total_charge_key]`` -- MACE's
    own ``mace_eval_configs`` builds an empty key specification and so
    evaluates every frame at total charge 0.

    ``neighbor_list`` (``"auto"``, ``"gpu"``, ``"cpu"``; :mod:`mace_lr.gpu_graph`)
    says where the graphs are built. ``"cpu"`` (default) is MACE's path: a
    ``DataLoader`` of host batches. ``"gpu"``, or ``"auto"`` with a CUDA
    ``device``, gives a :class:`DeviceLoader` of batches already on ``device``,
    equal to MACE's to round-off (the edges in another order within each
    sender, the label placeholders left out).
    """
    heads = getattr(model, "heads", None)
    if head is not None and (heads is None or head not in heads):
        raise ValueError(f"head {head!r} is not one of the model's heads {heads}")
    keyspec = data.KeySpecification.from_defaults()
    keys = {"total_charge_key": total_charge_key}
    if charges_key is not None:
        keys["charges_key"] = charges_key
    data.update_keyspec_from_kwargs(keyspec, keys)
    head_name = head or "Default"
    if resolve_neighbor_list(neighbor_list, device) == "gpu":
        return DeviceLoader(model, atoms_list, keyspec, head_name, batch_size, device)
    configs = [
        data.config_from_atoms(a, key_specification=keyspec, head_name=head_name)
        for a in atoms_list
    ]
    z_table = utils.AtomicNumberTable([int(z) for z in model.atomic_numbers])
    return torch_geometric.dataloader.DataLoader(
        dataset=[
            data.AtomicData.from_config(
                c, z_table=z_table, cutoff=float(model.r_max), heads=heads
            )
            for c in configs
        ],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

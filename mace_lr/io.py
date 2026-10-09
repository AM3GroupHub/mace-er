"""Loading models and turning structures into MACE batches.

Shared by the command-line tools, the MD engine and the tests, so every entry
point loads a model the same way: ``import mace_lr`` first (it registers
MACELR for unpickling), ``.to(device)`` after ``torch.load`` (``map_location``
leaves e3nn's compiled constants on the saving device), and a pickled
cuEquivariance model rebuilt from its weights (it does not survive pickling).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import torch
from mace import data
from mace.tools import torch_geometric, utils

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
    enable_cueq: bool = False,
) -> torch.nn.Module:
    """A ``.model`` file on ``device``, in eval mode, gradients off.

    ``dtype`` (``"float32"``/``"float64"``) casts it; ``enable_cueq`` converts
    it to cuEquivariance kernels.
    """
    import mace_lr  # noqa: F401, PLC0415  (registers MACELR for unpickling)
    from mace_lr.cueq import is_cueq, rebuild, to_cueq  # noqa: PLC0415

    model = torch.load(str(path), map_location=device, weights_only=False).to(device)
    if dtype is not None:
        saved = next(model.parameters()).dtype
        if saved != getattr(torch, dtype):
            logging.warning(f"{path} holds a {saved} model; converting it to {dtype}.")
        model = model.to(getattr(torch, dtype))
    if enable_cueq:
        model = to_cueq(model, device=device)
    elif is_cueq(model):
        model = rebuild(model, device=device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval()


def data_loader(
    model: torch.nn.Module,
    atoms_list: list,
    *,
    head: str | None = None,
    total_charge_key: str = "total_charge",
    charges_key: str | None = None,
    batch_size: int = 8,
) -> torch_geometric.dataloader.DataLoader:
    """MACE batches of ``atoms_list`` for ``model`` (its cutoff, elements, heads).

    The total charge is read from ``atoms.info[total_charge_key]`` -- MACE's
    own ``mace_eval_configs`` builds an empty key specification and so
    evaluates every frame at charge 0.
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

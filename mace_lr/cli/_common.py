"""Options and setup shared by ``mace_lr_eval_configs`` and ``mace_lr_diagnose``."""

from __future__ import annotations

import argparse
from typing import Any

import ase.io
import torch
from mace.tools import torch_tools

from mace_lr.gpu_graph import NEIGHBOR_LISTS
from mace_lr.io import data_loader, load_model


def add_device_options(parser: argparse.ArgumentParser, batch_size: int) -> None:
    """How the model runs: ``--device``, ``--default_dtype``, ``--batch_size``
    and ``--neighbor_list``."""
    parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--default_dtype", type=str, choices=["float32", "float64"], default="float64"
    )
    parser.add_argument("--batch_size", type=int, default=batch_size)
    parser.add_argument(
        "--neighbor_list",
        type=str,
        choices=list(NEIGHBOR_LISTS),
        default="auto",
        help="where the graphs are built: auto (the GPU with --device cuda), gpu, "
        "or cpu (MACE's matscipy path); the two agree to round-off",
    )


def add_loader_options(
    parser: argparse.ArgumentParser, total_charge_help: str | None = None
) -> None:
    """How frames become batches: ``--head`` and ``--total_charge_key``."""
    parser.add_argument("--head", type=str, default=None)
    parser.add_argument(
        "--total_charge_key",
        type=str,
        default="total_charge",
        help=total_charge_help,
    )


def load(args: argparse.Namespace) -> tuple[torch.nn.Module, torch.device]:
    """``args.model`` in ``args.default_dtype`` on ``args.device``, and the device."""
    torch_tools.set_default_dtype(args.default_dtype)
    device = torch_tools.init_device(args.device)
    model = load_model(args.model, device=args.device, dtype=args.default_dtype)
    return model, device


def read_frames(
    args: argparse.Namespace, model: torch.nn.Module, index: str, **keys: Any
) -> tuple[list, Any]:
    """The frames ``index`` of ``args.configs``, and MACE batches of them for ``model``."""
    atoms_list = ase.io.read(args.configs, index=index)
    loader = data_loader(
        model,
        atoms_list,
        head=args.head,
        total_charge_key=args.total_charge_key,
        batch_size=args.batch_size,
        device=args.device,
        neighbor_list=getattr(args, "neighbor_list", "auto"),
        **keys,
    )
    return atoms_list, loader

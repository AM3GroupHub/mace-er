"""``mace_lr_run_train``: stock ``mace_run_train`` that knows ``--model MACELR``.

Every MACE flag works unchanged. New: ``--model MACELR`` and
``--lr_arguments`` (a YAML/JSON file, inline JSON, or the block nested in the
``--config`` YAML) holding the deepmd-lr ``long_range`` block. Under the hood
the model name is aliased to ``MACELES`` -- the only name that passes
``configure_model``'s literal gates -- and the patched ``_build_model`` builds
a :class:`mace_lr.model.MACELR` because ``args.lr_arguments`` is set. The
per-epoch metrics gain ``lr_share_inter``, ``mean_abs_q`` and ``max_abs_q``.

Notes: the ``_compiled.model`` file MACE tries to write is skipped (MACELR
refuses TorchScript, and ``run_train`` swallows the exception); ``--enable_cueq
True`` trains with cuEquivariance and saves e3nn models (convert on
loading with ``enable_cueq=True``); ``--enable_oeq`` and ``--only_cueq`` are refused; ``--restart_latest`` with a changed ``alpha``
or ``charge_scale`` in the YAML is refused when the checkpoint is loaded.
"""

from __future__ import annotations

import ast
import glob
import logging
import os
import sys

import torch
from mace.tools.arg_parser import build_default_arg_parser

from mace_lr.cueq import is_cueq, to_e3nn
from mace_lr.register import (
    KEEP_ALL_HEADS,
    alias_model_args,
    extend_arg_parser,
    install_cli,
    read_lr_arguments,
)


def build_parser():
    return extend_arg_parser(build_default_arg_parser())


def prepare_args(args):
    """Resolve ``--lr_arguments`` and route ``--model MACELR`` through the MACELES alias."""
    if (
        getattr(args, "use_last_readout_only", False)
        and int(getattr(args, "num_interactions", 2)) == 1
    ):
        raise ValueError(
            "--use_last_readout_only True with --num_interactions 1 builds a model "
            "with no readouts (stock MACE 0.3.15 fails later with an empty "
            "torch.stack); drop the flag or use two interaction layers."
        )
    args.lr_arguments = read_lr_arguments(getattr(args, "lr_arguments", None))
    if args.lr_arguments is not None and getattr(args, "model", None) not in (
        "MACELR",
        "MACELES",
    ):
        raise ValueError(
            f"--lr_arguments is only meaningful with --model MACELR (got --model {args.model})"
        )
    shift_weights = [
        getattr(args, "charge_shift_weight", 0.0) or 0.0,
        getattr(args, "swa_charge_shift_weight", None) or 0.0,
    ]
    if any(w < 0 for w in shift_weights):
        raise ValueError(
            "--charge_shift_weight / --swa_charge_shift_weight must be >= 0"
        )
    if any(shift_weights) and getattr(args, "model", None) != "MACELR":
        raise ValueError(
            "--charge_shift_weight needs --model MACELR (only MACELR has charges to constrain)"
        )
    if getattr(args, "train_charge_head_only", False):
        if getattr(args, "model", None) != "MACELR":
            raise ValueError("--train_charge_head_only needs --model MACELR")
        if getattr(args, "foundation_model", None) is None:
            raise ValueError(
                "--train_charge_head_only freezes the short-range model, so it needs "
                "a trained one: pass --foundation_model <model> (a ScaleShiftMACE or "
                "a MACELR)"
            )
    if getattr(args, "foundation_head", None) == KEEP_ALL_HEADS:
        check_all_heads(args)
    args = alias_model_args(args)
    if getattr(args, "model_requested", None) == "MACELR":
        if (
            getattr(args, "foundation_model", None) is not None
            and getattr(args, "multiheads_finetuning", False)
            and getattr(args, "pt_train_file", None) is None
        ):
            logging.warning(
                "MACELR fine-tuning with --multiheads_finetuning True and no --pt_train_file: "
                "MACE will download its replay set; pass a local --pt_train_file or "
                "--multiheads_finetuning False to avoid that."
            )
    return args


def check_all_heads(args) -> None:
    """``--foundation_head all``: the foundation's heads must be ``--heads``', in order.

    MACE reduces a multi-head foundation to one head and copies that head's
    readouts into every head of the new model; ``all`` keeps every head
    instead (:func:`mace_lr.register.load_foundations_elements`), which is
    the curriculum's second stage for a model trained with several heads.
    """
    if getattr(args, "foundation_model", None) is None:
        raise ValueError("--foundation_head all needs --foundation_model")
    if getattr(args, "pt_train_file", None) is not None:
        raise ValueError(
            "--foundation_head all keeps the foundation's heads as they are; a replay "
            "head (--pt_train_file) cannot be added to them"
        )
    if not getattr(args, "heads", None):
        raise ValueError(
            "--foundation_head all needs --heads naming the foundation's heads"
        )
    wanted = list(ast.literal_eval(args.heads).keys())
    model = torch.load(args.foundation_model, map_location="cpu", weights_only=False)
    have = list(getattr(model, "heads", None) or [])
    if len(have) < 2 or have != wanted:
        raise ValueError(
            f"--foundation_head all: the foundation's heads are {have} and --heads "
            f"names {wanted}; they must be the same heads in the same order"
        )


def main(argv: list[str] | None = None) -> None:
    install_cli()
    parser = build_parser()
    args = parser.parse_args(argv)
    args = prepare_args(args)
    # Not at the top: importing this module (prepare_args, say) should not
    # pull in MACE's heavy training CLI.
    from mace.cli.run_train import run  # noqa: PLC0415

    run(args)
    if getattr(args, "mace_lr_cueq", False):
        write_e3nn_models(args)


def write_e3nn_models(args) -> list[str]:
    """After a cuEquivariance run, rewrite the saved ``.model`` files as e3nn.

    cuEquivariance models do not survive pickling (cuequivariance-torch 0.12),
    so the files are e3nn; load them with ``LongRangeCalculator(...,
    enable_cueq=True)`` or ``build_evaluator(..., enable_cueq=True)`` to run
    with the kernels. Covers the final and stage-two models in ``model_dir``
    and the per-tag copies in ``checkpoints_dir``. Checkpoints (state dicts)
    stay in the cuEquivariance layout and restart with ``--enable_cueq True``.
    """
    written = []
    paths = set()
    for folder in {args.model_dir, args.checkpoints_dir}:
        paths |= set(glob.glob(os.path.join(folder, f"{args.name}*.model")))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for path in sorted(paths):
        if path.endswith("_compiled.model"):
            continue
        model = torch.load(path, map_location=device, weights_only=False).to(device)
        if not is_cueq(model):
            continue
        torch.save(to_e3nn(model, device=device).to("cpu"), path)
        written.append(path)
        logging.info(f"{path}: saved as e3nn (trained with cuEquivariance)")
    return written


if __name__ == "__main__":
    main(sys.argv[1:])

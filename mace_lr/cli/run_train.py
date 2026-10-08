"""``mace_lr_run_train``: stock ``mace_run_train`` that knows ``--model MACELR``.

Every MACE flag works unchanged. New: ``--model MACELR`` and
``--lr_arguments`` (a YAML/JSON file, or inline JSON) holding the deepmd-lr
``long_range`` block. Under the hood the model name is aliased to ``MACELES``
-- the only name that passes ``configure_model``'s literal gates -- and the
patched ``_build_model`` builds a :class:`mace_lr.model.MACELR` because
``args.lr_arguments`` is set. The per-epoch metrics gain ``lr_share_inter``,
``mean_abs_q`` and ``max_abs_q``.

Notes: the ``_compiled.model`` file MACE tries to write is skipped (MACELR
refuses TorchScript, and ``run_train`` swallows the exception); ``--enable_cueq``
and ``--enable_oeq`` are refused; ``--restart_latest`` with a changed ``alpha``
or ``charge_scale`` in the YAML is refused when the checkpoint is loaded.
"""

from __future__ import annotations

import logging
import sys

import mace_lr  # noqa: F401  (imports mace first; installs the core patches)
from mace_lr.register import (
    alias_model_args,
    extend_arg_parser,
    install_cli,
    read_lr_arguments,
)


def build_parser():
    from mace.tools.arg_parser import build_default_arg_parser  # noqa: PLC0415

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


def main(argv: list[str] | None = None) -> None:
    install_cli()
    parser = build_parser()
    args = parser.parse_args(argv)
    args = prepare_args(args)
    from mace.cli.run_train import run  # noqa: PLC0415  (after install_cli rebinding)

    run(args)


if __name__ == "__main__":
    main(sys.argv[1:])

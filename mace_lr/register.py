"""Register MACELR with mace-torch 0.3.15 without editing it.

MACE has no plugin registry: ``--model`` is a fixed ``choices`` list, model
construction is an if-chain in ``mace.tools.model_script_utils._build_model``,
``extract_config_mace_model`` returns ``{"error": ...}`` for any class it does
not know, and ``get_params_options`` enumerates parameter groups with no
catch-all. The patches below are idempotent and delegate to the originals for
every stock model. Two tiers:

* :func:`install_core` -- applied at ``import mace_lr`` (so a pickled
  ``.model`` rebuilt inside a bare ``MACECalculator``, ``extract_model`` or
  ``remove_pt_head`` works). In ``mace.tools.scripts_utils`` and
  ``mace.tools.model_script_utils``: the vendored ``extract_config_mace_model``,
  the ``_build_model`` branch that returns MACELR when ``args.lr_arguments`` is
  set, the ``charge_readouts`` optimizer group, ``remove_pt_head`` and
  ``load_foundations_elements``; in ``mace.modules``: the local block in
  ``interaction_classes`` and the product block's sync-free cuEquivariance
  ``forward``.
* :func:`install_cli` -- called by the wrapper CLIs only. Imports
  ``mace.cli.run_train`` (heavy) and rebinds the names it imported with
  ``from ... import``, plus ``mace.tools.train.MACELoss`` (extra metrics).
  :func:`extend_arg_parser` adds ``MACELR`` to ``--model`` and ``--lr_arguments``.

``docs/upstream.md`` maps every patch to the lines an ACEsuit/mace PR would
change instead.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import logging
import os
import sys
from typing import Any

import mace.tools.model_script_utils as model_script_utils
import mace.tools.scripts_utils as scripts_utils
import torch
import yaml
from e3nn import o3
from mace import modules
from mace.modules.blocks import EquivariantProductBasisBlock

from mace_lr.argcheck import LongRangeSettings
from mace_lr.cueq import to_cueq
from mace_lr.loss import wrap
from mace_lr.metrics import LongRangeMACELoss
from mace_lr.model import MACELR, LocalResidualInteractionBlock
from mace_lr.model.locality import block_flag

SUPPORTED_MODEL_ALIASES = ("MACELES", "FoundationMACELES")
_ORIGINALS: dict[str, Any] = {}


# --------------------------------------------------------------------------- vendored
def extract_config_mace_model(model: torch.nn.Module) -> dict[str, Any]:
    """``mace.tools.scripts_utils.extract_config_mace_model`` (0.3.15) plus MACELR.

    Vendored because the original's class-name check is its first statement
    and returns early, so a delegating wrapper cannot reach the body. For every
    class other than MACELR the original is called; for MACELR the same config
    is built and ``lr_arguments`` (the resolved ``long_range`` block) is added.
    """
    if model.__class__.__name__ != "MACELR":
        return _ORIGINALS["extract_config_mace_model"](model)

    def radial_to_name(radial_type):
        if radial_type == "BesselBasis":
            return "bessel"
        if radial_type == "GaussianBasis":
            return "gaussian"
        if radial_type == "ChebychevBasis":
            return "chebyshev"
        return radial_type

    def radial_to_transform(radial):
        if not hasattr(radial, "distance_transform"):
            return None
        if radial.distance_transform.__class__.__name__ == "AgnesiTransform":
            return "Agnesi"
        if radial.distance_transform.__class__.__name__ == "SoftTransform":
            return "Soft"
        return radial.distance_transform.__class__.__name__

    scale = model.scale_shift.scale
    shift = model.scale_shift.shift
    heads = model.heads if hasattr(model, "heads") else ["default"]
    if model.num_interactions.item() > 1:
        model_mlp_irreps = o3.Irreps(str(model.readouts[-1].hidden_irreps))
        mlp_irreps = o3.Irreps(f"{model_mlp_irreps.count((0, 1)) // len(heads)}x0e")
        gate = model.readouts[-1].non_linearity._modules["acts"][0].f  # noqa: SLF001
    else:
        # One interaction layer: MACE builds no NonLinearReadoutBlock, so the
        # constructor never reads MLP_irreps or gate. mace-torch 0.3.15 stores
        # the int 1 here, and remove_pt_head then crashes on
        # ``model_config["MLP_irreps"].count((0, 1))`` for every one-layer
        # multi-head model. The scalar count is the per-head width
        # remove_pt_head uses to re-slice ``linear_1`` of the only MLP a
        # one-layer MACELR can have: an ``mlp`` charge head.
        mlp_irreps = o3.Irreps(f"{_charge_mlp_width(model) or 1}x0e")
        gate = None
    try:
        correlation = (
            len(model.products[0].symmetric_contractions.contractions[0].weights) + 1
        )
    except AttributeError:
        correlation = model.products[0].symmetric_contractions.contraction_degree
    config = {
        "r_max": model.r_max.item(),
        "num_bessel": len(model.radial_embedding.bessel_fn.bessel_weights),
        "num_polynomial_cutoff": model.radial_embedding.cutoff_fn.p.item(),
        "max_ell": model.spherical_harmonics._lmax,  # noqa: SLF001
        "interaction_cls": model.interactions[-1].__class__,
        "interaction_cls_first": model.interactions[0].__class__,
        "num_interactions": model.num_interactions.item(),
        "num_elements": len(model.atomic_numbers),
        "hidden_irreps": o3.Irreps(str(model.products[0].linear.irreps_out)),
        "edge_irreps": model.edge_irreps if hasattr(model, "edge_irreps") else None,
        "MLP_irreps": mlp_irreps,
        "gate": gate,
        "use_reduced_cg": (
            model.use_reduced_cg if hasattr(model, "use_reduced_cg") else False
        ),
        "use_so3": model.use_so3 if hasattr(model, "use_so3") else False,
        "use_edge_irreps_first": (
            model.use_edge_irreps_first
            if hasattr(model, "use_edge_irreps_first")
            else False
        ),
        "use_agnostic_product": (
            model.use_agnostic_product
            if hasattr(model, "use_agnostic_product")
            else False
        ),
        "use_last_readout_only": (
            model.use_last_readout_only
            if hasattr(model, "use_last_readout_only")
            else False
        ),
        "use_embedding_readout": (hasattr(model, "embedding_readout")),
        "readout_cls": model.readouts[-1].__class__,
        "cueq_config": model.cueq_config if hasattr(model, "cueq_config") else None,
        "atomic_energies": model.atomic_energies_fn.atomic_energies.cpu().numpy(),
        "avg_num_neighbors": model.interactions[0].avg_num_neighbors,
        "atomic_numbers": model.atomic_numbers,
        "correlation": correlation,
        "radial_type": radial_to_name(
            model.radial_embedding.bessel_fn.__class__.__name__
        ),
        "embedding_specs": (
            model.embedding_specs if hasattr(model, "embedding_specs") else None
        ),
        "apply_cutoff": model.apply_cutoff if hasattr(model, "apply_cutoff") else True,
        "radial_MLP": scripts_utils.extract_radial_MLP(model),
        "pair_repulsion": hasattr(model, "pair_repulsion_fn"),
        "distance_transform": radial_to_transform(model.radial_embedding),
        "atomic_inter_scale": scale.cpu().numpy(),
        "atomic_inter_shift": shift.cpu().numpy(),
        "heads": heads,
        "lr_arguments": model.lr_arguments,
    }
    return config


def _charge_mlp_width(model: torch.nn.Module) -> int | None:
    """Per-head hidden width of an ``mlp`` charge head, or None (``copy_readouts``)."""
    settings = model.lr_settings
    if settings.charge_net.type != "mlp":
        return None
    return int(settings.charge_net.neuron[-1])


# --------------------------------------------------------------------------- patches
def _build_model(args, model_config, model_config_foundation, heads):
    """``_build_model`` that returns MACELR when ``args.lr_arguments`` is set.

    ``configure_model`` only lets ``MACE``/``ScaleShiftMACE``/``MACELES`` through
    its foundation gate (and renames MACELES -> FoundationMACELES), so the
    wrapper CLI aliases ``--model MACELR`` to ``MACELES`` and sets
    ``args.lr_arguments``; a stock ``--model MACELES`` run in a process that
    imported mace_lr still delegates because it has no ``lr_arguments``.
    """
    lr_args = getattr(args, "lr_arguments", None)
    if lr_args is None or args.model not in SUPPORTED_MODEL_ALIASES:
        return _ORIGINALS["_build_model"](
            args, model_config, model_config_foundation, heads
        )
    if isinstance(lr_args, str):
        lr_args = read_lr_arguments(lr_args)
    sr_shift = (lr_args or {}).get("sr_shift", "mean")

    if args.model == "FoundationMACELES":
        config = dict(model_config_foundation)
        foundation_lr = config.pop("lr_arguments", None)  # a MACELR foundation (graft)
        if foundation_lr is not None:
            r_max = float(config["r_max"])
            new_alpha = LongRangeSettings.from_dict(lr_args, r_max=r_max).alpha
            old_alpha = LongRangeSettings.from_dict(foundation_lr, r_max=r_max).alpha
            if abs(new_alpha - old_alpha) > 1e-12:
                raise ValueError(
                    f"the foundation MACELR was trained with alpha={old_alpha}; the new "
                    f"lr_arguments give alpha={new_alpha}. alpha cannot change when "
                    "starting from trained weights."
                )
        if sr_shift == "mean":
            config["atomic_inter_shift"] = (
                model_script_utils._determine_atomic_inter_shift(  # noqa: SLF001
                    args.mean, heads
                )
            )
        logging.info(
            "Building MACELR from a foundation model (the charge head is transferred "
            "with the readouts when both are MACELR)"
        )
        return MACELR(lr_arguments=lr_args, **config)

    logging.info("Building MACELR (ScaleShiftMACE + latent charges + nvalchemiops PME)")
    return MACELR(
        lr_arguments=lr_args,
        **model_config,
        pair_repulsion=args.pair_repulsion,
        distance_transform=args.distance_transform,
        correlation=args.correlation,
        gate=modules.gate_dict[args.gate],
        interaction_cls_first=modules.interaction_classes[args.interaction_first],
        MLP_irreps=o3.Irreps(args.MLP_irreps),
        atomic_inter_scale=args.std,
        atomic_inter_shift=args.mean if sr_shift == "mean" else [0.0] * len(heads),
        radial_MLP=ast.literal_eval(args.radial_MLP),
        radial_type=args.radial_type,
        heads=heads,
        embedding_specs=args.embedding_specs,
        use_embedding_readout=args.use_embedding_readout,
        use_last_readout_only=args.use_last_readout_only,
        use_agnostic_product=args.use_agnostic_product,
    )


def get_params_options(
    args: argparse.Namespace, model: torch.nn.Module
) -> dict[str, Any]:
    """``get_params_options`` plus a ``charge_readouts`` group, appended LAST,
    and for a model with dipoles or induced terms a ``multipoles`` group after it.

    Optimizer state dicts are restored positionally on ``--restart_latest``,
    so the new groups must come after MACE's own. The charge head and the
    multipole readouts must land in exactly one group and no parameter in two
    -- MACE's function has no catch-all and an unlisted submodule would
    silently never be optimised (ChengUCB/mace at ``0e868db`` lists only
    ``les_readouts``, so its u, κ and α readouts keep their initial weights).
    Parameters stock MACE itself leaves out (a fine-tuned model's
    ``bessel_weights``) are logged, not refused.
    """
    options = _ORIGINALS["get_params_options"](args, model)
    charge_readouts = getattr(model, "charge_readouts", None)
    head_only = getattr(args, "train_charge_head_only", False)
    if charge_readouts is None:
        if head_only:
            raise ValueError("--train_charge_head_only needs a MACELR (a charge head)")
        return options

    head_params = list(charge_readouts.parameters())
    factors = json.loads(getattr(args, "lr_params_factors", "{}") or "{}")
    group = {
        "name": "charge_readouts",
        "params": head_params,
        "weight_decay": 0.0,
        "lr": factors.get("charge_readouts_lr_factor", 1.0) * args.lr,
    }
    if head_only:
        # Explicitly enable the head, even on a model loaded for inference.
        head = {id(p) for p in head_params}
        for p in model.parameters():
            p.requires_grad_(id(p) in head)
        options["params"] = [group]
        n_head = sum(p.numel() for p in head_params)
        n_all = sum(p.numel() for p in model.parameters())
        logging.info(
            f"--train_charge_head_only: training the charge head ({n_head} parameters), "
            f"the other {n_all - n_head} are frozen"
        )
        return options

    options["params"].append(group)
    multipoles = getattr(model, "multipoles", None)
    multipole_params = [] if multipoles is None else list(multipoles.parameters())
    if multipole_params:
        factor = factors.get("multipoles_lr_factor", 1.0)
        # A learning rate of 0 alone does not freeze them: SWALR anneals every
        # group to swa_lr. Without gradients no optimizer, scheduler or weight
        # decay moves them; the group stays for --restart_latest. Set either
        # way, so that a model saved frozen trains its readouts again when the
        # factor is no longer 0.
        for p in multipole_params:
            p.requires_grad_(factor != 0.0)
        options["params"].append(
            {
                "name": "multipoles",
                "params": multipole_params,
                "weight_decay": 0.0,
                "lr": factor * args.lr,
            }
        )
    seen: dict[int, int] = {}
    for group in options["params"]:
        group["params"] = list(group["params"])
        for p in group["params"]:
            seen[id(p)] = seen.get(id(p), 0) + 1
    names = {id(p): n for n, p in model.named_parameters()}
    missing = set(names) - set(seen)
    duplicated = [k for k, v in seen.items() if v > 1]
    required = {id(p) for p in head_params} | {id(p) for p in multipole_params}
    if duplicated or (missing & required):
        raise RuntimeError(
            "optimizer parameter groups do not cover the model exactly once: missing "
            f"{sorted(names[i] for i in missing)}, duplicated {sorted(names[i] for i in duplicated)}"
        )
    if missing:
        # Stock MACE leaves a foundation model's bessel_weights unoptimised.
        logging.info(
            "parameters outside every optimizer group (as in stock MACE, not trained): "
            f"{sorted(names[i] for i in missing)}"
        )
    return options


# --------------------------------------------------------------------------- tiers
def install_core() -> None:
    """Patch ``scripts_utils`` / ``model_script_utils`` (idempotent, import-time)."""
    if _ORIGINALS.get("core_installed"):
        return
    _ORIGINALS["extract_config_mace_model"] = scripts_utils.extract_config_mace_model
    _ORIGINALS["_build_model"] = model_script_utils._build_model  # noqa: SLF001
    _ORIGINALS["get_params_options"] = scripts_utils.get_params_options
    scripts_utils.extract_config_mace_model = extract_config_mace_model
    model_script_utils.extract_config_mace_model = extract_config_mace_model
    model_script_utils._build_model = _build_model  # noqa: SLF001
    scripts_utils.get_params_options = get_params_options
    _ORIGINALS["remove_pt_head"] = scripts_utils.remove_pt_head
    scripts_utils.remove_pt_head = remove_pt_head
    _ORIGINALS["load_foundations_elements"] = (
        model_script_utils.load_foundations_elements
    )
    model_script_utils.load_foundations_elements = load_foundations_elements
    _install_sync_free_product()
    _register_interaction_class()
    _ORIGINALS["core_installed"] = True


def _register_interaction_class() -> None:
    """``--interaction LocalResidualInteractionBlock``: the block by name.

    ``configure_model`` resolves ``args.interaction`` through the plain dict
    ``mace.modules.interaction_classes``; :func:`extend_arg_parser` adds the
    name to the argparse choices.
    """
    modules.interaction_classes.setdefault(
        "LocalResidualInteractionBlock", LocalResidualInteractionBlock
    )


def _install_sync_free_product() -> None:
    """The product block's cuEquivariance path without a host synchronisation.

    mace-torch 0.3.15 turns the one-hot ``node_attrs`` into element indices
    with ``torch.nonzero``, whose output size is data-dependent and so reads
    the device every call -- one synchronisation per interaction layer and
    step in MD. ``argmax`` over a one-hot row gives the same index without
    one (and 0 for the agnostic product's all-ones column). The e3nn path is
    unchanged.
    """
    original = EquivariantProductBasisBlock.forward

    def forward(self, node_feats, sc, node_attrs):
        config = getattr(self, "cueq_config", None)
        if config is None or not (
            config.enabled and (config.optimize_all or config.optimize_symmetric)
        ):
            return original(self, node_feats, sc, node_attrs)
        if getattr(self, "use_agnostic_product", False):
            node_attrs = torch.ones(
                (node_feats.shape[0], 1),
                dtype=node_feats.dtype,
                device=node_feats.device,
            )
        if config.layout_str == "mul_ir":
            node_feats = torch.transpose(node_feats, 1, 2)
        index_attrs = node_attrs.argmax(dim=1).int()
        node_feats = self.symmetric_contractions(node_feats.flatten(1), index_attrs)
        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)

    EquivariantProductBasisBlock.forward = forward


#: ``--foundation_head all``: a multi-head foundation whose heads are the new
#: model's (same names, same order) keeps every head -- readouts, scale and
#: shift per head, and the charge head -- instead of being reduced to one head
#: whose readouts MACE would then copy into every head of the new model.
KEEP_ALL_HEADS = "all"


def _same_heads(model, model_foundations) -> bool:
    """A multi-head foundation with exactly the new model's heads, in order."""
    theirs = list(getattr(model_foundations, "heads", None) or [])
    return len(theirs) > 1 and theirs == list(getattr(model, "heads", None) or [])


def _copy_state(ours: torch.nn.Module, theirs: torch.nn.Module, what: str) -> None:
    """``theirs``' state into ``ours``; the shapes must agree key by key."""
    ours_shapes = {k: tuple(v.shape) for k, v in ours.state_dict().items()}
    theirs_shapes = {k: tuple(v.shape) for k, v in theirs.state_dict().items()}
    if ours_shapes != theirs_shapes:
        raise ValueError(
            f"foundation_head all: the foundation's {what} do not match the new "
            f"model's (same heads, so the layouts should agree): {theirs_shapes} "
            f"vs {ours_shapes}"
        )
    ours.load_state_dict(theirs.state_dict())


def _transfer_every_head(
    model, model_foundations, table, load_readout: bool, original, **kwargs
):
    """The same-heads transfer: MACE's body transfer, then every head as it is."""
    kwargs.pop("use_scale", None)
    kwargs.pop("use_shift", None)
    model = original(
        model,
        model_foundations,
        table,
        load_readout=False,
        use_scale=False,
        use_shift=False,
        **kwargs,
    )
    theirs = getattr(model_foundations, "scale_shift", None)
    if theirs is not None and getattr(model, "scale_shift", None) is not None:
        model.scale_shift.scale = theirs.scale.clone()
        model.scale_shift.shift = theirs.shift.clone()
    if not load_readout:
        return model
    _copy_state(model.readouts, model_foundations.readouts, "energy readouts")
    transferred = "energy readouts, scale and shift"
    if hasattr(model, "charge_readouts") and hasattr(
        model_foundations, "charge_readouts"
    ):
        ours, donors = model.charge_readouts, model_foundations.charge_readouts
        same = ours.head_type == donors.head_type and {
            k: tuple(v.shape) for k, v in ours.state_dict().items()
        } == {k: tuple(v.shape) for k, v in donors.state_dict().items()}
        if same:
            ours.load_state_dict(donors.state_dict())
            _rescale_charge_head(model, model_foundations)
            transferred += " and the charge head"
        else:
            logging.warning(
                "Foundation charge head does not match this model's (type or width); "
                "the charge head starts from a fresh initialisation."
            )
    logging.info(
        f"foundation_head all: transferred the {transferred} of every head "
        f"{list(model.heads)}."
    )
    return model


def _rescale_charge_head(model, model_foundations) -> None:
    """A different ``charge_scale`` is absorbed into the last linear layer."""
    ratio = float(model_foundations.lr_q_prefactor) / float(model.lr_q_prefactor)
    if ratio == 1.0:
        return
    with torch.no_grad():
        for block in model.charge_readouts:
            last = block.linear_2 if hasattr(block, "linear_2") else block.linear
            last.weight.mul_(ratio)
            if getattr(last, "bias", None) is not None:
                last.bias.mul_(ratio)


def load_foundations_elements(
    model, model_foundations, table, load_readout=False, **kwargs
):
    """MACE's foundation transfer, plus the charge head when both models are MACELR.

    The energy readouts are transferred by MACE when ``load_readout`` is set
    (``--foundation_filter_elements``); the charge head follows the same rule
    and the same recipe (repeat per head, ``linear_2`` scaled by sqrt(heads)),
    by running MACE's transfer once more with the charge readouts standing in
    for the energy readouts. A different ``charge_scale`` is absorbed into the
    last linear layer so the charges are unchanged. Mismatched charge heads
    (type or width) are left freshly initialised, with a warning.

    A multi-head foundation with the new model's heads (``--foundation_head
    all``, :data:`KEEP_ALL_HEADS`) keeps every head: the readouts, scale and
    shift of each head, and the charge head, are copied as they are.
    """
    original = _ORIGINALS["load_foundations_elements"]
    n_found = int(model_foundations.num_interactions)
    if _has_local_block(model_foundations) or (_has_local_block(model) and n_found > 1):
        raise ValueError(
            "foundation transfer with LocalResidualInteractionBlock layers is not "
            "supported yet: MACE's loader expects linear_up and a MACE skip_tp in "
            "every layer it copies. Train the local model from scratch (or from a "
            "one-layer foundation, which touches layer 1 only)."
        )
    if _same_heads(model, model_foundations):
        return _transfer_every_head(
            model, model_foundations, table, load_readout, original, **kwargs
        )
    if len(getattr(model_foundations, "heads", None) or []) > 1:
        raise ValueError(
            f"the foundation has heads {list(model_foundations.heads)} and the new "
            f"model {list(getattr(model, 'heads', []))}: reduce the foundation to one "
            "head (foundation_head: <name>) or give the new model the foundation's "
            "heads in the same order (foundation_head: all)."
        )
    model = original(
        model, model_foundations, table, load_readout=load_readout, **kwargs
    )
    if not load_readout:
        return model
    if not (
        hasattr(model, "charge_readouts")
        and hasattr(model_foundations, "charge_readouts")
    ):
        return model
    ours, theirs = model.charge_readouts, model_foundations.charge_readouts
    same = ours.head_type == theirs.head_type and len(ours) == len(theirs)
    if same and ours.head_type == "mlp":
        same = ours[0].hidden_irreps.count((0, 1)) // len(model.heads) == theirs[
            0
        ].hidden_irreps.count((0, 1))
    if not same:
        logging.warning(
            "Foundation charge head does not match this model's (type or width); "
            "the charge head starts from a fresh initialisation."
        )
        return model
    saved = (model.readouts, model_foundations.readouts)
    try:
        model.readouts = ours
        model_foundations.readouts = theirs
        original(model, model_foundations, table, load_readout=True, **kwargs)
    finally:
        model.readouts, model_foundations.readouts = saved
    _rescale_charge_head(model, model_foundations)
    logging.info("Transferred the foundation charge head (charge_readouts).")
    return model


def remove_pt_head(model: torch.nn.Module, head_to_keep: str | None = None):
    """``remove_pt_head`` that honours ``charge_head_map`` and ``KEEP_ALL_HEADS``.

    MACE slices every ``readouts`` key to the kept head's columns, which for a
    head that borrows another head's charge model is the wrong (unused) set.
    The original runs once for the kept head and, when it is mapped, once for
    its owner; the owner's sliced charge head replaces the kept one. With
    ``head_to_keep == "all"`` (``--foundation_head all``) the model is returned
    as it is: every head is transferred by :func:`load_foundations_elements`.
    """
    if head_to_keep == KEEP_ALL_HEADS:
        logging.info(
            f"foundation_head all: keeping the foundation's heads {list(model.heads)}"
        )
        return model
    original = _ORIGINALS["remove_pt_head"]
    reduced = original(model, head_to_keep)
    settings = getattr(model, "lr_settings", None)  # a stock MACE has none
    if settings is None or not settings.charge_head_map:
        return reduced
    kept = reduced.heads[0]
    owner = settings.charge_head_map.get(kept)
    if owner is None or owner == kept:
        return reduced
    donor = original(model, owner)
    reduced.charge_readouts.load_state_dict(donor.charge_readouts.state_dict())
    return reduced


def _rebind(module) -> None:
    """Point the names ``module`` imported from MACE with ``from ... import`` at the wrappers."""
    for name, wrapper in (
        ("extract_config_mace_model", extract_config_mace_model),
        ("get_params_options", get_params_options),
        ("remove_pt_head", remove_pt_head),
    ):
        if hasattr(module, name):
            setattr(module, name, wrapper)


#: Modules that bind ``extract_config_mace_model`` by ``from ... import`` (mace 0.3.15).
CLI_BINDING_MODULES = (
    "mace.cli.run_train",
    "mace.cli.select_head",
    "mace.cli.convert_e3nn_cueq",
    "mace.cli.convert_cueq_e3nn",
    "mace.cli.convert_e3nn_oeq",
    "mace.cli.convert_oeq_e3nn",
)


def install_cli() -> None:
    """Rebind the names ``mace.cli.run_train`` imported, and ``mace.tools.train.MACELoss``."""
    install_core()
    if _ORIGINALS.get("cli_installed"):
        return
    # `mace.tools` re-exports its `train` function, which shadows the submodule
    # under attribute access; go through the module registry instead.
    train_module = importlib.import_module("mace.tools.train")

    for name in CLI_BINDING_MODULES:
        _rebind(importlib.import_module(name))
    train_module.MACELoss = LongRangeMACELoss

    # The neutrality penalty wraps the loss MACE builds, in both stages.
    run_train_module = importlib.import_module("mace.cli.run_train")
    _ORIGINALS["get_loss_fn"] = run_train_module.get_loss_fn
    _ORIGINALS["get_swa"] = run_train_module.get_swa
    run_train_module.get_loss_fn = _get_loss_fn
    run_train_module.get_swa = _get_swa
    _ORIGINALS["configure_model"] = run_train_module.configure_model
    run_train_module.configure_model = _configure_model
    _ORIGINALS["cli_installed"] = True


def _configure_model(args, *rest, **kwargs):
    """MACE's ``configure_model``, then cuEquivariance for a MACELR (``--enable_cueq``).

    mace-torch 0.3.15 converts only class names on a literal allow-list, after
    an ``assert``; for a MACELR the wrapper CLI clears ``enable_cueq`` and sets
    ``mace_lr_cueq``, and the conversion happens here -- after the model is
    built and any foundation weights are loaded in e3nn layout.
    """
    model, output_args = _ORIGINALS["configure_model"](args, *rest, **kwargs)
    if getattr(args, "mace_lr_cueq", False):
        logging.info("Converting MACELR to cuEquivariance for training")
        model = to_cueq(model, device=args.device)
    return model, output_args


def _get_loss_fn(args, *rest, **kwargs):
    loss_fn = _ORIGINALS["get_loss_fn"](args, *rest, **kwargs)
    return wrap(
        loss_fn,
        getattr(args, "charge_shift_weight", 0.0),
        getattr(args, "charge_shift_loss", "mse"),
    )


def _get_swa(args, *rest, **kwargs):
    swa, swas = _ORIGINALS["get_swa"](args, *rest, **kwargs)
    if swa is not None:
        weight = getattr(args, "swa_charge_shift_weight", None)
        if weight is None:
            weight = getattr(args, "charge_shift_weight", 0.0)
        swa.loss_fn = wrap(
            swa.loss_fn, weight, getattr(args, "charge_shift_loss", "mse")
        )
        if weight:
            logging.info(f"Stage two loss with the neutrality penalty: {swa.loss_fn!r}")
    return swa, swas


def read_lr_arguments(spec: str | dict[str, Any] | None) -> dict[str, Any] | None:
    """A ``long_range`` block: a dict, a YAML/JSON file path, inline JSON, or the
    block nested under ``lr_arguments:`` in a ``--config`` YAML (configargparse
    hands a nested mapping over as its Python repr)."""
    if spec is None or isinstance(spec, dict):
        return spec
    text = spec.strip()
    if os.path.isfile(text):
        with open(text) as fh:
            body = fh.read()
        if text.endswith((".yaml", ".yml")):
            return yaml.safe_load(body) or {}
        return json.loads(body)
    if text.startswith("{"):
        return _inline_block(text)
    raise FileNotFoundError(
        f"--lr_arguments: {spec!r} is neither a file nor inline JSON"
    )


def _inline_block(text: str) -> dict[str, Any]:
    """Inline JSON, or the Python repr of a mapping (a nested ``--config`` block)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as json_error:
        try:
            block = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            raise ValueError(
                f"--lr_arguments: neither valid JSON ({json_error.msg} at column "
                f"{json_error.colno}) nor a YAML mapping: {text[:60]!r}"
            ) from json_error
    if not isinstance(block, dict):
        raise ValueError(
            f"--lr_arguments: expected a mapping, got {type(block).__name__}"
        )
    return block


def _has_local_block(model) -> bool:
    return any(
        block_flag(block, "strictly_local")
        for block in getattr(model, "interactions", [])
    )


def extend_arg_parser(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``MACELR`` to ``--model``, the local block to ``--interaction``, and
    the ``--lr_arguments`` option (wrapper CLI)."""
    model_action = parser._option_string_actions.get("--model")  # noqa: SLF001
    if (
        model_action is not None
        and model_action.choices is not None
        and "MACELR" not in model_action.choices
    ):
        model_action.choices = list(model_action.choices) + ["MACELR"]
    # Not --interaction_first: the first layer must stay a MACE block.
    action = parser._option_string_actions.get("--interaction")  # noqa: SLF001
    if (
        action is not None
        and action.choices is not None
        and "LocalResidualInteractionBlock" not in action.choices
    ):
        action.choices = list(action.choices) + ["LocalResidualInteractionBlock"]
    if "--lr_arguments" not in parser._option_string_actions:  # noqa: SLF001
        parser.add_argument(
            "--lr_arguments",
            type=str,
            default=None,
            help="long_range block for MACELR: path to a YAML/JSON file, inline JSON, "
            "or the block nested under lr_arguments in the --config YAML",
        )
    if "--train_charge_head_only" not in parser._option_string_actions:  # noqa: SLF001
        parser.add_argument(
            "--train_charge_head_only",
            action="store_true",
            help="MACELR fine-tuning stage: freeze every parameter except the charge "
            "head (charge_readouts), which learns from the energy/force residual; "
            "needs --foundation_model",
        )
    if "--charge_shift_weight" not in parser._option_string_actions:  # noqa: SLF001
        parser.add_argument(
            "--charge_shift_weight",
            type=float,
            default=0.0,
            help="MACELR: weight of the charge-neutrality penalty on the projection "
            "shift (Q - sum q_raw)/N per graph (deepmd-lr ener_lr); 0 = off",
        )
        parser.add_argument(
            "--swa_charge_shift_weight",
            type=float,
            default=None,
            help="the same weight in the SWA / stage-two loss (default: --charge_shift_weight)",
        )
        parser.add_argument(
            "--charge_shift_loss",
            choices=["mse", "mae"],
            default="mse",
            help="mean of the squared (mse) or absolute (mae) shift",
        )
    return parser


def alias_model_args(args: argparse.Namespace) -> argparse.Namespace:
    """``--model MACELR`` -> the MACELES alias that passes configure_model's gates."""
    if getattr(args, "model", None) == "MACELR":
        args.model_requested = "MACELR"
        args.model = "MACELES"
        args.les_arguments = None
        if getattr(args, "lr_arguments", None) is None:
            args.lr_arguments = {}
        if getattr(args, "enable_oeq", False):
            raise ValueError("MACELR does not support --enable_oeq")
        if getattr(args, "only_cueq", False):
            raise ValueError(
                "use --enable_cueq True for MACELR (it trains with cuEquivariance and "
                "saves an e3nn model that is rebuilt with cuEquivariance on load); "
                "--only_cueq is not supported"
            )
        if getattr(args, "enable_cueq", False):
            # MACE's own conversion asserts a class-name list; ours runs in the
            # configure_model wrapper instead (see register._configure_model).
            args.enable_cueq = False
            args.mace_lr_cueq = True
        # MACE configures logging inside run(); print so the notice is not swallowed.
        print(
            "mace_lr_run_train: model requested MACELR (routed through the MACELES branch)",
            file=sys.stderr,
        )
        logging.info("Model requested: MACELR (routed through the MACELES branch)")
    return args

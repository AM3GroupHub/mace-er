"""cuEquivariance for MACE and MACELR models: conversion both ways.

NVIDIA's cuEquivariance replaces e3nn's tensor products and symmetric
contractions with fused CUDA kernels; on a GB10 it made a MACELR evaluation
1.2–5.6x faster (more for two layers and larger systems). The conversion is
exact up to round-off (forces to 1e-15 eV/Å in float64, 2e-7 in float32).
It wraps MACE's own converters (``mace.cli.convert_e3nn_cueq`` /
``convert_cueq_e3nn``) and adds what they miss for a MACELR:

* the vendored ``extract_config_mace_model`` (which serialises the
  ``long_range`` block) is bound in both converter modules;
* the model lands on the requested device (MACE's back-conversion leaves it
  on the CPU) and the caller's default dtype is restored (the converters set
  it globally);
* a simulation-time charge-filter override survives the round trip.

**Files are always e3nn.** A cuEquivariance model does not survive
``torch.save``/``torch.load`` in cuequivariance-torch 0.12 (its fused
convolution then fails with "the number of inputs must match the number of
inputs of the polynomial"), so mace-lr saves e3nn models and converts after
loading; :func:`rebuild` repairs a pickled cuEquivariance model from its
weights. The e3nn model is also the portable copy: the cuEquivariance
kernels are NVIDIA-proprietary binaries.

Requires ``cuequivariance``, ``cuequivariance-torch`` and
``cuequivariance-ops-torch-cu13`` (or ``-cu12``) 0.12.
"""

from __future__ import annotations

import copy
from typing import Any

import torch

__all__ = ["available", "is_cueq", "rebuild", "to_cueq", "to_e3nn"]


def available() -> bool:
    """Whether cuEquivariance and its CUDA ops import."""
    try:
        import cuequivariance  # noqa: F401, PLC0415
        import cuequivariance_torch  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def is_cueq(model: torch.nn.Module) -> bool:
    """Whether ``model`` was built with an enabled cuEquivariance config."""
    # MACE keeps the config on its blocks (the products, interactions, readouts),
    # not on the model itself.
    for module in model.modules():
        config = getattr(module, "cueq_config", None)
        if config is not None and getattr(config, "enabled", False):
            return True
    return False


def _converters():
    if not available():
        raise ImportError(
            "cuEquivariance is not installed: pip install cuequivariance==0.12.0 "
            "cuequivariance-torch==0.12.0 cuequivariance-ops-torch-cu13==0.12.0"
        )
    import mace.cli.convert_cueq_e3nn as back  # noqa: PLC0415
    import mace.cli.convert_e3nn_cueq as forth  # noqa: PLC0415

    from mace_lr import register  # noqa: PLC0415  (register imports this module)

    register.install_core()
    # Imported before mace_lr (by mace.calculators, say), they hold the stock
    # extract_config_mace_model; install_cli rebinds them the same way.
    register._rebind(forth)
    register._rebind(back)
    return forth.run, back.run


def _carry_runtime_state(source: torch.nn.Module, target: torch.nn.Module) -> None:
    override = getattr(source, "_charge_filter_override", None)
    if override is not None and hasattr(target, "set_charge_filter"):
        target.set_charge_filter(override)


def _convert(model, device, which: int):
    settings = getattr(model, "lr_settings", None)
    if settings is not None and getattr(settings, "multipoles", False):
        raise NotImplementedError(
            "cuEquivariance conversion of models with dipoles or induced terms is not "
            "written yet: 0.3.15's converter assumes a scalar-only last layer and "
            "would drop its l > 0 weights (docs/multipoles.md). Use the e3nn model."
        )
    run = _converters()[which]
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(next(model.parameters()).dtype)
        out = run(copy.deepcopy(model), device=str(device)).to(device)
    finally:
        torch.set_default_dtype(dtype)
    _carry_runtime_state(model, out)
    return out.train(model.training)


def to_cueq(model: torch.nn.Module, device: Any = None) -> torch.nn.Module:
    """An equivalent model with cuEquivariance kernels (the input is not changed)."""
    if is_cueq(model):
        return model
    return _convert(model, device, 0)


def to_e3nn(model: torch.nn.Module, device: Any = None) -> torch.nn.Module:
    """An equivalent e3nn model (the input is not changed)."""
    if not is_cueq(model):
        return model
    return _convert(model, device, 1)


def rebuild(model: torch.nn.Module, device: Any = None) -> torch.nn.Module:
    """A working copy of a model loaded from a file: e3nn as is, cuEquivariance rebuilt.

    A pickled cuEquivariance model keeps its weights but not a working fused
    convolution; going through e3nn and back rebuilds it from the weights.
    """
    if not is_cueq(model):
        return model
    return to_cueq(to_e3nn(model, device=device), device=device)

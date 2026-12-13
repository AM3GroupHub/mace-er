"""cuEquivariance for MACE and MACEER models: conversion both ways.

NVIDIA's cuEquivariance replaces e3nn's tensor products and symmetric
contractions with fused CUDA kernels; on a GB10 it made a MACEER evaluation
1.2–5.6x faster (more for two layers and larger systems). The conversion is
exact up to round-off (forces to 1e-15 eV/Å in float64, 2e-7 in float32).
It wraps MACE's own converters (``mace.cli.convert_e3nn_cueq`` /
``convert_cueq_e3nn``) and adds what they miss for a MACEER:

* the vendored ``extract_config_mace_model`` (which serialises the
  ``long_range`` block) is bound in both converter modules;
* the model lands on the requested device (MACE's back-conversion leaves it
  on the CPU) and the caller's default dtype is restored (the converters set
  it globally);
* the convolution is fused on every CUDA device. MACE's converter fuses it
  only for the device string ``"cuda"`` (``conv_fusion=(device == "cuda")``),
  so ``"cuda:0"`` or ``"cuda:1"`` built the unfused convolution, which holds
  per-edge messages. On one B200 with a 29,160-atom cell in float32, the
  unfused charge-only model ran at 65.5 ms/step instead of 41.3 and peaked at
  25.4 GiB instead of 10.3. The conversion now passes ``"cuda"`` with the
  requested GPU current (:func:`_on_device`), and the caller's current device
  is restored. :func:`fused_convolutions` counts the fused convolutions of a
  model;
* a simulation-time charge-filter override survives the round trip;
* a model built where cuEquivariance was not installed records
  ``use_reduced_cg=True`` but holds its symmetric contractions in e3nn's
  original basis (MACE's wrapper builds the reduced basis only with
  cuEquivariance present), and MACE's converter would project those weights
  as reduced ones (a shape error). The conversion reads the basis from the
  contraction's coupling matrices instead (:func:`effective_reduced_cg`),
  which is the case of every model trained in an environment without
  cuEquivariance, the water models included;
* a last layer kept with its l > 0 channels (models with dipoles or an
  anisotropic α, :mod:`mace_er.model.last_layer`) keeps every output irrep
  of its symmetric contraction. MACE 0.3.15's converters assume a
  scalar-only last layer and transfer only its ``l = 0`` weights
  (``get_kmax_pairs``); ChengUCB/mace's ``keep_last_layer_irreps`` branch
  makes the same change.

**Files are always e3nn.** A cuEquivariance model does not survive
``torch.save``/``torch.load`` in cuequivariance-torch 0.12 (its fused
convolution then fails with "the number of inputs must match the number of
inputs of the polynomial"), so mace-er saves e3nn models and converts after
loading; :func:`rebuild` repairs a pickled cuEquivariance model from its
weights. The e3nn model is also the portable copy: the cuEquivariance
kernels are NVIDIA-proprietary binaries. ``copy.deepcopy`` breaks it the
same way (``SegmentedPolynomial.__reduce__`` rebuilds the module from its
constructor, on the CPU, and drops MACE's fused ``forward``);
:func:`copy_model` copies onto a device and fuses again, and the MD engine
copies a model to another GPU with it.

**On by default on a GPU.** ``enable_cueq`` of the calculator, of
:func:`mace_er.io.load_model` and of :func:`mace_er.nvalchemi.setup.build_evaluator`
defaults to ``None``: cuEquivariance for a model on a CUDA device when it is
installed, e3nn otherwise (:func:`wanted`; its fused kernels are CUDA's).
``True`` requires it, ``False`` keeps e3nn. With the default, a model the
converter refuses runs in e3nn with a warning (:func:`as_requested`).
Training stays opt-in (``--enable_cueq True``).

Requires ``cuequivariance``, ``cuequivariance-torch`` and
``cuequivariance-ops-torch-cu13`` (or ``-cu12``) 0.12.
"""

from __future__ import annotations

import contextlib
import copy
import logging
from typing import Any

import torch

__all__ = [
    "as_requested",
    "available",
    "copy_model",
    "effective_reduced_cg",
    "fused_convolutions",
    "is_cueq",
    "rebuild",
    "to_cueq",
    "to_e3nn",
    "wanted",
]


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

    from mace_er import register  # noqa: PLC0415  (register imports this module)

    register.install_core()
    # Imported before mace_er (by mace.calculators, say), they hold the stock
    # extract_config_mace_model; install_cli rebinds them the same way.
    register._rebind(forth)
    register._rebind(back)
    return forth.run, back.run


def _carry_runtime_state(source: torch.nn.Module, target: torch.nn.Module) -> None:
    override = getattr(source, "_charge_filter_override", None)
    if override is not None and hasattr(target, "set_charge_filter"):
        target.set_charge_filter(override)


def effective_reduced_cg(model: torch.nn.Module) -> bool:
    """Whether ``model``'s e3nn symmetric contractions hold cuEquivariance's
    reduced coupling basis (module docstring); a cuEquivariance model keeps
    its recorded setting."""
    flag = bool(getattr(model, "use_reduced_cg", False))
    contractions = getattr(
        model.products[0].symmetric_contractions, "contractions", None
    )
    if not flag or contractions is None:
        return flag
    from e3nn import o3  # noqa: PLC0415
    from mace.tools.cg import U_matrix_real  # noqa: PLC0415

    first = contractions[0]
    irrep_out = model.products[0].symmetric_contractions.irreps_out[0].ir
    stored = getattr(first, f"U_matrix_{first.correlation}")
    original = U_matrix_real(
        irreps_in=first.coupling_irreps,
        irreps_out=o3.Irreps(str(irrep_out)),
        correlation=first.correlation,
        use_cueq_cg=False,
        dtype=stored.dtype,
    )[-1].to(stored.device)
    same = stored.shape == original.shape and torch.allclose(
        stored, original, rtol=1e-5, atol=1e-6
    )
    return not same


@contextlib.contextmanager
def _full_last_layer(full: bool):
    """While open, both converters transfer every output irrep of the last
    layer's symmetric contraction when ``full`` (module docstring)."""
    import mace.cli.convert_cueq_e3nn as back  # noqa: PLC0415
    import mace.cli.convert_e3nn_cueq as forth  # noqa: PLC0415

    if not full:
        yield
        return
    originals = {module: module.get_kmax_pairs for module in (forth, back)}

    def every_irrep(num_product_irreps: int, correlation: int, num_layers: int):
        if correlation not in (2, 3):
            raise NotImplementedError(f"Correlation {correlation} not supported")
        return [[i, num_product_irreps] for i in range(num_layers)]

    try:
        for module in originals:
            module.get_kmax_pairs = every_irrep
        yield
    finally:
        for module, original in originals.items():
            module.get_kmax_pairs = original


def fused_convolutions(model: torch.nn.Module) -> int:
    """How many of ``model``'s convolutions run cuEquivariance's fused kernel
    (MACE's ``with_cueq_conv_fusion``; zero for an e3nn model)."""
    return sum(
        "original_forward" in vars(module)
        and type(module).__module__.startswith("cuequivariance_torch")
        for module in model.modules()
    )


def _on_device(device: torch.device):
    """The device string for MACE's converters and the context to call them in.

    MACE's e3nn -> cuEquivariance converter fuses the convolution only for
    the string ``"cuda"`` itself (``conv_fusion=(device == "cuda")``); for
    ``"cuda:1"`` it builds the unfused ``ChannelWiseTensorProduct`` instead, a
    different module that cannot be fused afterwards. A CUDA device is
    therefore passed as ``"cuda"`` with its GPU made current, so the model is
    built fused on that GPU; the caller's current device is restored on exit.
    """
    if device.type != "cuda":
        return str(device), contextlib.nullcontext()
    return "cuda", torch.cuda.device(device)


def _convert(model, device, which: int):
    from mace_er.model.last_layer import has_full_last_layer  # noqa: PLC0415

    run = _converters()[which]
    if device is None:
        device = next(model.parameters()).device
    device = torch.device(device)
    where, current = _on_device(device)
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(next(model.parameters()).dtype)
        source = copy.deepcopy(model)
        source.use_reduced_cg = effective_reduced_cg(source)
        with _full_last_layer(has_full_last_layer(model)), current:
            out = run(source, device=where).to(device)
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


def wanted(enable_cueq: bool | None, device: Any) -> bool:
    """Whether a model on ``device`` runs with cuEquivariance: ``enable_cueq``
    itself when given, else (``None``, the default) on a CUDA device when
    cuEquivariance is installed."""
    if enable_cueq is None:
        return torch.device(device).type == "cuda" and available()
    return bool(enable_cueq)


def as_requested(
    model: torch.nn.Module, enable_cueq: bool | None, device: Any = None
) -> torch.nn.Module:
    """``model`` converted to cuEquivariance when :func:`wanted`, else as it is.

    With the default (``None``) a conversion that fails leaves the model in
    e3nn and logs why, so that the default never stops a run e3nn can do;
    an explicit ``True`` raises instead.
    """
    if device is None:
        device = next(model.parameters()).device
    if not wanted(enable_cueq, device):
        return model
    try:
        return to_cueq(model, device=device)
    except Exception as exc:
        if enable_cueq is not None:
            raise
        logging.warning(
            f"cuEquivariance conversion failed ({type(exc).__name__}: {exc}); "
            "running in e3nn. Pass enable_cueq=False to skip the attempt."
        )
        return model


def copy_model(model: torch.nn.Module, device: Any = None) -> torch.nn.Module:
    """``copy.deepcopy(model)`` on ``device`` (the model's own by default), with
    its fused convolutions working (module docstring)."""
    if device is None:
        device = next(model.parameters()).device
    out = copy.deepcopy(model).to(device)
    copies = dict(out.named_modules())
    for name, module in model.named_modules():
        fused = "original_forward" in vars(module)
        cuet = type(module).__module__.startswith("cuequivariance_torch")
        if fused and cuet and "original_forward" not in vars(copies[name]):
            from mace.modules.wrapper_ops import with_cueq_conv_fusion  # noqa: PLC0415

            with_cueq_conv_fusion(copies[name])
    return out


def rebuild(model: torch.nn.Module, device: Any = None) -> torch.nn.Module:
    """A working copy of a model loaded from a file: e3nn as is, cuEquivariance rebuilt.

    A pickled cuEquivariance model keeps its weights but not a working fused
    convolution; going through e3nn and back rebuilds it from the weights.
    """
    if not is_cueq(model):
        return model
    return to_cueq(to_e3nn(model, device=device), device=device)

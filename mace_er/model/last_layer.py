"""The last interaction layer with its equivariant channels kept (docs/multipoles.md).

mace-torch 0.3.15 builds the last layer for scalars only: its interaction's
skip connection, its product and its readout take ``hidden_irreps[0]``
(``models.py:167-170, 221-224``), so a one-layer model has no l > 0 feature at
all and the last layer of a deeper one has none either. A dipole or an
anisotropic polarizability needs them. ChengUCB/mace adds
``keep_last_layer_irreps``, two conditions in ``MACE.__init__`` that keep
``hidden_irreps`` there; 0.3.15 has no such flag, so :func:`keep_last_layer_irreps`
rebuilds the three modules afterwards with the full ``hidden_irreps``, with
the constructor arguments MACE used (the copied construction is MIT, like
MACE). Nothing else in the model depends on the last layer's irreps.

The rebuilt modules are freshly initialised. The model's configuration
(``extract_config_mace_model``) is unchanged by the rebuild except that
``hidden_irreps`` of a one-layer model now reads the full irreps, which is
what rebuilding it needs; the trigger is in ``lr_arguments``, so a model
rebuilt from its config gets the same layer.
"""

from __future__ import annotations

from typing import Any

import torch
from e3nn import o3
from mace.modules.blocks import (
    EquivariantProductBasisBlock,
    LinearReadoutBlock,
    NonLinearReadoutBlock,
)

__all__ = ["has_full_last_layer", "keep_last_layer_irreps"]


def has_full_last_layer(model: torch.nn.Module) -> bool:
    """Whether the last product outputs every irrep of ``hidden_irreps``."""
    first = o3.Irreps(str(model.products[0].linear.irreps_out))
    last = o3.Irreps(str(model.products[-1].linear.irreps_out))
    return first == last and any(ir.l > 0 for _, ir in last)


def keep_last_layer_irreps(model: torch.nn.Module, kwargs: dict[str, Any]) -> None:
    """Rebuild the last interaction, product and readout of ``model`` with the
    full ``hidden_irreps`` (``kwargs`` are the ``ScaleShiftMACE`` arguments it
    was built with). A no-op when the layer already has them."""
    hidden = o3.Irreps(str(kwargs["hidden_irreps"]))
    if not any(ir.l > 0 for _, ir in hidden):
        raise ValueError(
            f"hidden_irreps={hidden} has no l > 0 channels; a dipole or an "
            "anisotropic polarizability needs at least 1o (max_L >= 1)"
        )
    if o3.Irreps(str(model.products[-1].linear.irreps_out)) == hidden:
        return
    n = int(model.num_interactions.item())
    last = n - 1
    old = model.interactions[last]
    inter = type(old)(
        node_attrs_irreps=old.node_attrs_irreps,
        node_feats_irreps=old.node_feats_irreps,
        edge_attrs_irreps=old.edge_attrs_irreps,
        edge_feats_irreps=old.edge_feats_irreps,
        target_irreps=old.target_irreps,
        hidden_irreps=hidden,
        avg_num_neighbors=old.avg_num_neighbors,
        edge_irreps=old.edge_irreps,
        radial_MLP=old.radial_MLP,
        cueq_config=old.cueq_config,
        oeq_config=old.oeq_config,
    )
    correlation = kwargs["correlation"]
    if isinstance(correlation, int):
        correlation = [correlation] * n
    # MACE: the first product takes the residual skip only after a residual
    # first block; every later product always takes it.
    use_sc = True if last > 0 else "Residual" in str(kwargs["interaction_cls_first"])
    prod = EquivariantProductBasisBlock(
        node_feats_irreps=inter.target_irreps,
        target_irreps=hidden,
        correlation=correlation[last],
        num_elements=kwargs["num_elements"],
        use_sc=use_sc,
        cueq_config=kwargs.get("cueq_config"),
        oeq_config=kwargs.get("oeq_config"),
        use_reduced_cg=model.use_reduced_cg,
        use_agnostic_product=model.use_agnostic_product,
    )
    heads = list(model.heads)
    out = o3.Irreps(f"{len(heads)}x0e")
    if n == 1:
        readout = LinearReadoutBlock(
            hidden, out, kwargs.get("cueq_config"), kwargs.get("oeq_config")
        )
    else:
        readout_cls = kwargs.get("readout_cls") or NonLinearReadoutBlock
        readout = readout_cls(
            hidden,
            (len(heads) * o3.Irreps(str(kwargs["MLP_irreps"]))).simplify(),
            kwargs["gate"],
            out,
            len(heads),
            kwargs.get("cueq_config"),
            kwargs.get("oeq_config"),
        )
    dtype = next(model.parameters()).dtype
    model.interactions[last] = inter.to(dtype)
    model.products[last] = prod.to(dtype)
    model.readouts[-1] = readout.to(dtype)

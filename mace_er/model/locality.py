# SPDX-License-Identifier: LGPL-3.0-or-later
"""The receptive field of a MACE / MACEER stack, from the blocks' own declarations.

Protocol: an interaction block class may declare these class attributes
(absent means stock MACE semantics):

``strictly_local``
    The block's output at node ``i`` depends only on edges whose receiver is
    ``i`` and on ``i``'s own input features; senders enter through their
    species and the edge geometry only. A stack whose layers 2+ are all
    strictly local has a receptive field of one ``r_max`` at any depth
    (layer 1 of any MACE is strictly local already).
``padding_inert``
    Every per-edge term carries a factor that is exactly zero, in value and
    gradient, for ``|r| >= r_max`` (the cutoff envelope), whatever
    ``apply_cutoff`` says; see :func:`mace_er.model.graph.padding_is_inert`.
``takes_envelope``
    ``forward`` accepts ``envelope=u(r)`` (``[n_edges, 1]``, the model's
    ``radial_embedding.cutoff_fn`` applied to the raw lengths), which
    :func:`mace_er.model.graph.short_range_block` passes.

Everything here is host-only (no device reads), so the MD engine can call it
once per model.
"""

from __future__ import annotations

from typing import Any

__all__ = ["block_flag", "receptive_hops"]


def block_flag(block: Any, name: str) -> bool | None:
    """The block class's declaration ``name``, or None when it makes none."""
    value = getattr(type(block), name, None)
    return None if value is None else bool(value)


def receptive_hops(model: Any) -> int:
    """How many ``r_max`` an atom's energy and raw charge can see.

    1 for layer 1, plus one for every later block that is not declared
    ``strictly_local``: ``num_interactions`` for a stock MACE, 1 for a stack
    whose layers 2+ are :class:`~mace_er.model.local_block.LocalResidualInteractionBlock`.
    """
    blocks = list(model.interactions)
    return 1 + sum(
        0 if block_flag(block, "strictly_local") else 1 for block in blocks[1:]
    )

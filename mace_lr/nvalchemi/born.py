# SPDX-License-Identifier: LGPL-3.0-or-later
"""Born effective charges and the field force, for the MD engine.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/born.py``):
:func:`screening_factor`, :func:`edge_born_response` (``index_add_`` in place
of DeePMD-kit's ``segment_sum``) and :func:`field_force`.

.. math:: Z_{i,\\alpha\\beta} = q_i\\,\\delta_{\\alpha\\beta}
    + \\tfrac12 \\sum_{e:\\,dst(e)=i} r_{e\\alpha} g_{e\\beta}
    - \\tfrac12 \\sum_{e:\\,src(e)=i} r_{e\\alpha} g_{e\\beta}

with ``r_e = x_src - x_dst`` (the engine's ``edge_vec``) and ``g_e = d raw /
d r_e`` from **one** VJP of the summed raw charges: exact only when an atom's
raw charge depends on its own edges alone (a receptive field of one
``r_max``: one MACE interaction layer, or local blocks for layers 2+). The
term is even under ``r -> -r`` (``g`` flips with it), so MACE's opposite edge
convention does not change it as long as ``g`` is taken with respect to the
same buffer as ``r``.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import torch

__all__ = ["edge_born_response", "field_force", "screening_factor"]


def screening_factor(eps_inf: Any) -> float:
    r"""``sqrt(eps_inf)``: model charges to screened charges (reporting only)."""
    if isinstance(eps_inf, bool) or not isinstance(eps_inf, Real):
        raise TypeError(f"eps_inf must be a positive finite number, got {eps_inf!r}")
    value = float(eps_inf)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            f"eps_inf must be positive and finite, got {eps_inf!r}; the vacuum "
            "value is 1.0 and a physical high-frequency dielectric constant is "
            "at least that."
        )
    return math.sqrt(value)


def edge_born_response(g, vec, edge_index, edge_mask, n_node: int) -> torch.Tensor:
    """The edge half of the Born tensor per node, ``(n_node, 3, 3)``.

    Each directed edge contributes ``+1/2 r (x) g`` to its destination and
    ``-1/2 r (x) g`` to its source; padding edges are masked out.
    """
    g = g * edge_mask[:, None].to(g.dtype)
    outer = vec[:, :, None] * g[:, None, :]
    out = torch.zeros((n_node, 3, 3), dtype=outer.dtype, device=outer.device)
    out.index_add_(0, edge_index[1].to(torch.int64), outer, alpha=0.5)
    out.index_add_(0, edge_index[0].to(torch.int64), outer, alpha=-0.5)
    return out


def field_force(born: torch.Tensor, efield: Any) -> torch.Tensor:
    """``F_i = Z_i^T E`` for ``born`` ``(nf, nloc, 3, 3)`` and a field in V/Å; eV/Å."""
    e = torch.as_tensor(efield, dtype=born.dtype, device=born.device).reshape(3)
    return torch.einsum("fiab,a->fib", born, e)

# SPDX-License-Identifier: LGPL-3.0-or-later
"""Born effective charges and the field force, for the MD engine.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/born.py``):
:func:`edge_born_response` (``index_add_`` in place of DeePMD-kit's
``segment_sum``) and :func:`field_force`; :func:`screening_factor` lives in
:mod:`mace_er.fitting.charge` (the calculator and the CLI use it too) and is
re-exported here.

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

from typing import Any

import torch

from mace_er.fitting.charge import screening_factor

__all__ = ["edge_born_response", "field_force", "screening_factor"]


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
    """``F_i = Z_i^T E`` for ``born`` ``(n, 3, 3)`` and a field in V/Å; eV/Å."""
    e = torch.as_tensor(efield, dtype=born.dtype, device=born.device).reshape(3)
    return torch.einsum("a,iab->ib", e, born)

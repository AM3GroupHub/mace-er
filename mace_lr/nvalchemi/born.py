# SPDX-License-Identifier: LGPL-3.0-or-later
"""Born effective charges and the field force, for the MD engine.

Ported from deepmd-lr (``dev-md`` @ ``3967793``, ``deepmd_lr/born.py``):
:func:`edge_born_response` (``index_add_`` in place of DeePMD-kit's
``segment_sum``) and :func:`field_force`; :func:`screening_factor` lives in
:mod:`mace_lr.fitting.charge` (the calculator and the CLI use it too) and is
re-exported here.

The engine's Born tensor has its charge part in the evaluator's
``born_form``. The default since 2026-11-24 is the pair form (B), qNEP's
Eq. 28 and ``main``'s, assembled by :func:`edge_born_response`:
``q_i δ + ½ Σ_{dst=i} r ⊗ g − ½ Σ_{src=i} r ⊗ g``. It obeys the acoustic sum
rule as it is. ``born_form="moment"`` gives the local ``∂P/∂r`` (moment) form
(A) of :mod:`mace_lr.model.born` (docs/multipoles.md, "Born charges"), the
engine's from 2026-11-11 to 2026-11-24, assembled by
:func:`edge_moment_response`:

.. math:: Z_{i,\\alpha\\beta} = q_i\\,\\delta_{\\alpha\\beta}
    - \\sum_{e:\\,src(e)=i} r_{e\\alpha} g_{e\\beta}

with ``r_e = x_src - x_dst`` (the engine's ``edge_vec``) and ``g_e = d raw /
d r_e`` from **one** VJP of the summed raw charges: exact only when an atom's
raw charge depends on its own edges alone (a receptive field of one
``r_max``: one MACE interaction layer, or local blocks for layers 2+). Each
edge adds to its source, the neighbour, which may be a ghost of another
partition; the driver returns ghost shares to their owners as it returns
forces. The term ``r_e ⊗ g_e`` is even under ``r -> -r`` (``g`` flips with
it): it is MACE's ``d_e ⊗ ∂q~_rcv/∂d_e``, MACE's sender being the engine's
source. The projection's moment is left out along every axis, as
:mod:`mace_lr.model.born` leaves it out; the driver adds the acoustic sum
rule (:func:`mace_lr.nvalchemi.driver.evaluate_partitioned`).
Both forms use the same ``g``; the driver adds ``q_i δ`` and, by default, the
sum rule's mean shift, which is round-off for the pair form.
"""

from __future__ import annotations

from typing import Any

import torch

from mace_lr.fitting.charge import screening_factor

__all__ = [
    "edge_born_response",
    "edge_moment_response",
    "field_force",
    "screening_factor",
]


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


def edge_moment_response(g, vec, edge_index, edge_mask, n_node: int) -> torch.Tensor:
    """The edge part of the ``∂P/∂r`` Born tensor per node, ``(n_node, 3, 3)``.

    Each directed edge contributes ``-r (x) g`` to its source; padding edges
    are masked out.
    """
    g = g * edge_mask[:, None].to(g.dtype)
    outer = vec[:, :, None] * g[:, None, :]
    out = torch.zeros((n_node, 3, 3), dtype=outer.dtype, device=outer.device)
    out.index_add_(0, edge_index[0].to(torch.int64), outer, alpha=-1.0)
    return out


def field_force(born: torch.Tensor, efield: Any) -> torch.Tensor:
    """``F_i = Z_i^T E`` for ``born`` ``(n, 3, 3)`` and a field in V/Å; eV/Å."""
    e = torch.as_tensor(efield, dtype=born.dtype, device=born.device).reshape(3)
    return torch.einsum("a,iab->ib", e, born)

"""Small helpers shared by the model, the calculator and the tests."""

from __future__ import annotations

import torch

from mace_lr.argcheck import alpha_safety, default_alpha  # noqa: F401  (re-exported)
from mace_lr.lr.term import classify_pbc  # noqa: F401  (re-exported)

__all__ = ["alpha_safety", "classify_pbc", "default_alpha", "displaced_cell"]


def displaced_cell(
    cell: torch.Tensor, displacement: torch.Tensor | None
) -> torch.Tensor:
    """The strained cell MACE uses for its edge shifts but does not return.

    ``prepare_graph`` applies ``cell + cell @ sym(D)`` (``sym(D) = ½(D + Dᵀ)``)
    inside ``get_symmetric_displacement`` and discards it; ``GraphContext.cell``
    is the unstrained one. Feeding that to a long-range term gives an
    identically zero long-range virial (upstream ``MACELES`` does exactly
    this). Rebuilding the strained cell here keeps ``−∂E/∂D`` complete.
    """
    cell3 = cell.reshape(-1, 3, 3)
    if displacement is None:
        return cell3
    sym = 0.5 * (displacement + displacement.transpose(-1, -2))
    return cell3 + torch.matmul(cell3, sym)

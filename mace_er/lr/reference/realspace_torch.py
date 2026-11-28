r"""The screened real-space half of the Ewald split, as a lattice sum.

.. math::
    E_{real} = \frac12 \sum_{i,j}\sum_{\mathbf n}{}^{'}
               q_i q_j \frac{\operatorname{erfc}(\alpha |r_{ij} + \mathbf n\cdot A|)}
                            {|r_{ij} + \mathbf n\cdot A|}

(the prime excludes ``i = j`` at ``n = 0``), truncated at ``r_cutoff``. Pure
torch, differentiable, chunked over image shifts so the memory is O(N^2) not
O(N^2 M). Together with the reciprocal term it reproduces Madelung constants
and lets torch-pme's full Coulomb energy be compared against ``recip - self -
background`` alone. Never used by the model: the short-range network learns
this part.
"""

from __future__ import annotations

import itertools
import math

import torch


def realspace_erfc_energy(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    r_cutoff: float,
) -> torch.Tensor:
    """Total real-space erfc energy (scalar) in e^2/A for one periodic cell."""
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {tuple(cell.shape)}")
    reciprocal = 2.0 * math.pi * torch.linalg.inv(cell.detach()).T
    # Plane spacing along a_i is 2 pi / |b_i|; that many images reach r_cutoff.
    n_max = (
        torch.ceil(r_cutoff * reciprocal.norm(dim=1) / (2.0 * math.pi)).long().tolist()
    )
    delta = positions.unsqueeze(1) - positions.unsqueeze(0)  # (N, N, 3)
    qq = charges.unsqueeze(1) * charges.unsqueeze(0)
    eye = torch.eye(positions.shape[0], dtype=torch.bool, device=positions.device)
    energy = torch.zeros((), dtype=positions.dtype, device=positions.device)
    for miller in itertools.product(*[range(-n, n + 1) for n in n_max]):
        shift = torch.tensor(miller, dtype=cell.dtype, device=cell.device) @ cell
        d = delta + shift
        r2 = (d * d).sum(-1)
        exclude = eye if miller == (0, 0, 0) else torch.zeros_like(eye)
        within = (r2.detach() <= r_cutoff**2) & ~exclude
        if not bool(within.any()):
            continue
        safe_r = torch.sqrt(torch.where(within, r2, torch.ones_like(r2)))
        pair = torch.where(
            within, qq * torch.erfc(alpha * safe_r) / safe_r, torch.zeros_like(r2)
        )
        energy = energy + 0.5 * pair.sum()
    return energy

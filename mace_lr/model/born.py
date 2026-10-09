"""Born effective charges of the batched model by explicit autograd, any depth.

The engine's Born tensor (:mod:`mace_lr.nvalchemi.born`, deepmd-lr's
definition) is the local, translation-invariant

.. math::
    Z_{i,ab} = q_i \\delta_{ab} + \\tfrac12 \\sum_j d_{ij,a}
    \\left( \\frac{\\partial \\tilde q_i}{\\partial r_{j,b}}
         + \\frac{\\partial \\tilde q_j}{\\partial r_{i,b}} \\right),
    \\qquad d_{ij} = r_j - r_i \\ (\\text{minimum image}),

with ``q`` the projected charges and ``q~`` the raw ones (before the
total-charge projection); it is not the derivative of ``sum_j q_j r_j``, which
a periodic cell leaves undefined. The engine assembles it from one VJP per
edge, exact for one interaction layer. Here the Jacobian is taken by autograd,
one backward per atom: slow, independent of the engine's edge assembly, and
valid for any depth as long as every pair interacts through one image, i.e.
the receptive field ``num_interactions * r_max`` is below half the shortest
cell height (refused otherwise: use a supercell).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from mace_lr.io import data_loader

__all__ = ["born_charges_reference"]


def _minimum_image(delta: torch.Tensor, cell: torch.Tensor, pbc) -> torch.Tensor:
    """``delta`` ``(..., 3)`` folded to the nearest image along the periodic axes."""
    frac = delta @ torch.linalg.inv(cell)
    periodic = torch.tensor(list(pbc), device=delta.device)
    frac = torch.where(periodic, frac - torch.round(frac), frac)
    return frac @ cell


def born_charges_reference(
    model: Any,
    atoms: Any,
    *,
    head: str | None = None,
    total_charge_key: str = "total_charge",
) -> np.ndarray:
    """``(N, 3, 3)`` raw Born tensors (``eps_inf = 1``, the model's own sign)."""
    if not hasattr(model, "charge_readouts"):
        raise ValueError("Born charges need a MACELR (a model with a charge head)")
    device = next(model.parameters()).device
    r_max = float(model.r_max)
    reach = int(model.num_interactions) * r_max
    pbc = tuple(bool(p) for p in atoms.pbc)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    if any(pbc):
        volume = abs(np.linalg.det(cell))
        heights = [
            volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
            for k in range(3)
            if pbc[k]
        ]
        if 2.0 * reach >= min(heights):
            raise ValueError(
                f"the receptive field {reach:.2f} A ({int(model.num_interactions)} x "
                f"r_max {r_max}) reaches more than one image of a neighbour in this "
                f"cell (shortest periodic height {min(heights):.2f} A): the Born "
                "tensor's pair vectors are then ambiguous. Use a supercell."
            )
    batch = next(
        iter(
            data_loader(
                model,
                [atoms],
                head=head,
                total_charge_key=total_charge_key,
                batch_size=1,
            )
        )
    ).to(device)
    data = batch.to_dict()
    positions = data["positions"].detach().clone().requires_grad_(True)
    data["positions"] = positions
    out = model(data, training=False, compute_force=False)
    charges = out["charges"].detach()
    raw = out["charges_raw"]
    n = positions.shape[0]
    # J[j, i, b] = d raw_j / d r_{i,b}
    jac = torch.zeros((n, n, 3), dtype=positions.dtype, device=device)
    for j in range(n):
        (g,) = torch.autograd.grad(raw[j], positions, retain_graph=j < n - 1)
        jac[j] = g
    pos = positions.detach()
    delta = pos[None, :, :] - pos[:, None, :]  # d[i, j] = r_j - r_i
    if any(pbc):
        delta = _minimum_image(
            delta, torch.as_tensor(cell, dtype=pos.dtype, device=device), pbc
        )
    pair = 0.5 * (jac + jac.transpose(0, 1))  # [i, j, b]: (J[i,j,b] + J[j,i,b]) / 2
    born = torch.einsum("ija,ijb->iab", delta, pair)
    born = born + charges[:, None, None] * torch.eye(3, dtype=pos.dtype, device=device)
    return born.detach().cpu().numpy()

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
    n_atoms: int | None = None,
    rows_per_backward: int = 64,
) -> np.ndarray:
    """``(N, 3, 3)`` raw Born tensors (``eps_inf = 1``, the model's own sign).

    ``n_atoms`` restricts the result to the first atoms (a supercell built
    with ``atoms.repeat`` lists the original cell first, so a model whose
    receptive field exceeds half the cell is evaluated on a supercell and
    read off its first image). ``rows_per_backward`` Jacobian rows are taken
    in one batched backward (``is_grads_batched``); 1 falls back to a loop.
    A batched backward holds ``rows`` copies of the graph's gradients at
    once: on a large cell (thousands of atoms) lower ``rows_per_backward``
    or use 1, or the backward can exhaust the GPU's memory.
    """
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
    dtype = next(model.parameters()).dtype
    data = {
        k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point() else v
        for k, v in batch.to_dict().items()
    }
    n = data["positions"].shape[0]
    m = n if n_atoms is None else int(n_atoms)

    def forward():
        positions = data["positions"].detach().clone().requires_grad_(True)
        out = model(
            {**data, "positions": positions}, training=False, compute_force=False
        )
        return positions, out["charges"].detach(), out["charges_raw"]

    # Two views of the Jacobian J[j, i, b] = d raw_j / d r_{i,b}: by_charge[i, j]
    # for the first m charges and every position, by_position[j, i] for every
    # charge and the first m positions. Rows come in batched backward passes
    # where the model's compiled ops allow it, one at a time otherwise.
    def jacobian(rows: int):
        positions, charges, raw = forward()
        device_, dtype_ = positions.device, positions.dtype
        by_charge = torch.zeros((m, n, 3), dtype=dtype_, device=device_)
        by_position = torch.zeros((n, m, 3), dtype=dtype_, device=device_)
        eye = torch.eye(n, dtype=raw.dtype, device=device_)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            last = stop == n
            if rows == 1:
                (g,) = torch.autograd.grad(raw[start], positions, retain_graph=not last)
                g = g[None]
            else:
                (g,) = torch.autograd.grad(
                    raw,
                    positions,
                    grad_outputs=eye[start:stop],
                    retain_graph=not last,
                    is_grads_batched=True,
                )
            by_position[start:stop] = g[:, :m]
            if start < m:
                by_charge[start : min(stop, m)] = g[: max(0, min(stop, m) - start)]
        return positions, charges, by_charge, by_position

    rows = max(1, int(rows_per_backward))
    try:
        positions, charges, by_charge, by_position = jacobian(rows)
    except RuntimeError:
        if rows == 1:
            raise
        positions, charges, by_charge, by_position = jacobian(1)
    pos = positions.detach()
    delta = pos[None, :, :] - pos[:m, None, :]  # d[i, j] = r_j - r_i, i < m
    if any(pbc):
        delta = _minimum_image(
            delta, torch.as_tensor(cell, dtype=pos.dtype, device=device), pbc
        )
    pair = 0.5 * (by_charge + by_position.transpose(0, 1))  # [i, j, b]
    born = torch.einsum("ija,ijb->iab", delta, pair)
    born = born + charges[:m, None, None] * torch.eye(3, dtype=pos.dtype, device=device)
    return born.detach().cpu().numpy()

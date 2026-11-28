"""Born effective charges of the batched model by explicit autograd, any depth.

The engine's Born tensor (:mod:`mace_er.nvalchemi.born`, deepmd-lr's
definition) is the local, translation-invariant

.. math::
    Z_{i,ab} = q_i \\delta_{ab} + \\tfrac12 \\sum_j d_{ij,a}
    \\left( \\frac{\\partial \\tilde q_i}{\\partial r_{j,b}}
         + \\frac{\\partial \\tilde q_j}{\\partial r_{i,b}} \\right),
    \\qquad d_{ij} = r_j - r_i \\ (\\text{minimum image}),

with ``q`` the projected charges and ``q~`` the raw ones (before the
total-charge projection); it is not the derivative of ``sum_j q_j r_j``, which
a periodic cell leaves undefined. The engine assembles it from one VJP per
edge, exact when the receptive field is one ``r_max``. Here the Jacobian is
taken by autograd, one backward per atom: slow, independent of the engine's
edge assembly, and valid for any depth as long as every pair interacts
through one image, i.e. the receptive field ``receptive_hops * r_max``
(:func:`mace_er.model.locality.receptive_hops`) is below half the shortest
cell height (refused otherwise: use a supercell).
"""

from __future__ import annotations

from operator import index
from typing import Any

import numpy as np
import torch

from mace_er.io import data_loader
from mace_er.model.locality import receptive_hops

__all__ = ["born_charges_reference"]


def _minimum_image(delta: torch.Tensor, cell: torch.Tensor, pbc) -> torch.Tensor:
    """``delta`` ``(..., 3)`` folded to the nearest image along the periodic axes."""
    frac = delta @ torch.linalg.inv(cell)
    periodic = torch.tensor(list(pbc), device=delta.device)
    frac = torch.where(periodic, frac - torch.round(frac), frac)
    return frac @ cell


def _check_receptive_field(model: Any, cell: np.ndarray, pbc: tuple[bool, ...]) -> None:
    """Refuse a cell in which the receptive field reaches two images of a neighbour.

    The Born tensor's pair vectors are then ambiguous; a supercell resolves it.
    """
    r_max = float(model.r_max)
    hops = receptive_hops(model)
    reach = hops * r_max
    if not any(pbc):
        return
    volume = abs(np.linalg.det(cell))
    heights = [
        volume / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3]))
        for k in range(3)
        if pbc[k]
    ]
    if 2.0 * reach >= min(heights):
        raise ValueError(
            f"the receptive field {reach:.2f} A ({hops} x r_max {r_max}) "
            "reaches more than one image of a neighbour in this "
            f"cell (shortest periodic height {min(heights):.2f} A): the Born "
            "tensor's pair vectors are then ambiguous. Use a supercell."
        )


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
    or use 1, or the backward can exhaust the GPU's memory. A batched backward
    that fails (no batching rule, or out of memory) is retried one row at a
    time.
    """
    if not hasattr(model, "charge_readouts"):
        raise ValueError("Born charges need a MACEER (a model with a charge head)")
    n = len(atoms)
    m = n if n_atoms is None else index(n_atoms)
    rows = index(rows_per_backward)
    if not 1 <= m <= n:
        raise ValueError(f"n_atoms must be between 1 and {n}, got {m}")
    if rows < 1:
        raise ValueError("rows_per_backward must be positive")
    device = next(model.parameters()).device
    pbc = tuple(bool(p) for p in atoms.pbc)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    _check_receptive_field(model, cell, pbc)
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

    def evaluate(rows: int) -> np.ndarray:
        positions = data["positions"].detach().clone().requires_grad_(True)
        out = model(
            {**data, "positions": positions}, training=False, compute_force=False
        )
        raw = out["charges_raw"]
        pos = positions.detach()
        delta = pos[None, :, :] - pos[:m, None, :]
        if any(pbc):
            delta = _minimum_image(
                delta, torch.as_tensor(cell, dtype=dtype, device=device), pbc
            )
        born = out["charges"][:m, None, None].detach() * torch.eye(
            3, dtype=dtype, device=device
        )
        if not raw.requires_grad:
            return born.cpu().numpy()
        # Contract each Jacobian block immediately: keep neither the full
        # Jacobian nor an N x N identity, even when only m atoms are requested.
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            last = stop == n
            if rows == 1:
                (g,) = torch.autograd.grad(
                    raw[start], positions, retain_graph=not last, allow_unused=True
                )
                if g is not None:
                    g = g[None]
            else:
                cotangent = raw.new_zeros((stop - start, n))
                cotangent[
                    torch.arange(stop - start, device=device),
                    torch.arange(start, stop, device=device),
                ] = 1
                (g,) = torch.autograd.grad(
                    raw,
                    positions,
                    grad_outputs=cotangent,
                    retain_graph=not last,
                    is_grads_batched=True,
                    allow_unused=True,
                )
            if g is None:
                continue
            # J[j, i, b] = d raw_j / d r_{i,b}; accumulate both symmetric terms.
            born += 0.5 * torch.einsum("ija,jib->iab", delta[:, start:stop], g[:, :m])
            if start < m:
                end = min(stop, m)
                born[start:end] += 0.5 * torch.einsum(
                    "ija,ijb->iab", delta[start:end], g[: end - start]
                )
        return born.cpu().numpy()

    try:
        return evaluate(rows)
    except RuntimeError as exc:
        if rows == 1 or not any(
            message in str(exc).lower()
            for message in (
                "vmap",
                "batching",
                "doesn't have storage",
                "is_grads_batched",
                "out of memory",
            )
        ):
            raise
    return evaluate(1)

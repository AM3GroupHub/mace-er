"""Born effective charges of the batched model by explicit autograd, any depth.

With ``J_{ji,b} = d q~_j / d r_{i,b}`` the Jacobian of the raw charges (before
the total-charge projection), ``q`` the projected charges and ``d_ij = r_j -
r_i`` on the minimum image, three per-atom tensors are assembled:

.. math::
    Z^{flux}_{i,ab} &= q_i \\delta_{ab} + \\sum_j d_{ij,a} J_{ji,b} \\\\
    Z^{exact}_{i,ab} &= Z^{flux}_{i,ab} - \\tfrac1N \\Big(\\sum_j d_{ij,a}\\Big) S_{i,b},
        \\qquad S_i = \\sum_j J_{ji} \\\\
    Z^{pair}_{i,ab} &= q_i \\delta_{ab} + \\tfrac12 \\sum_j d_{ij,a} (J_{ji,b} + J_{ij,b})

``observable="exact"`` is the derivative of the dipole ``sum_j q_j r_j`` of
the projected charges, exact (and acoustic-sum-rule exact) for an isolated
system; under periodic boundaries the dipole is defined only modulo the
polarization quantum, the minimum-image centroid term is one choice among
many, and the sum rule is then missed by the image-wrap terms (~0.002 e per
atom in bulk water). ``"flux"`` drops the centroid term altogether -- the
local, translation-invariant dipole derivative, DFPT's ``Z*`` and the
``k -> 0`` limit of LES's periodic-polarization derivative, differing from
``"exact"`` by that term (large on a few-atom fixture, ~0.002 e rms in bulk
water); ``"pair"`` is deepmd-lr's symmetrised pair response (the
engine's historical default, :mod:`mace_lr.nvalchemi.born`), which obeys the
sum rule by construction but is not the dipole derivative.

The engine assembles ``"pair"`` and ``"flux"`` from one VJP per edge, exact
for one interaction layer. Here the Jacobian is taken by autograd, one
backward per atom: slow, independent of the engine's edge assembly, and valid
for any depth as long as every pair interacts through one image, i.e. the
receptive field ``num_interactions * r_max`` is below half the shortest cell
height (refused otherwise: use a supercell).
"""

from __future__ import annotations

from operator import index
from typing import Any

import numpy as np
import torch

from mace_lr.io import data_loader

__all__ = ["BORN_REFERENCE_OBSERVABLES", "born_charges_reference"]

#: Per-atom definitions this reference can assemble (module docstring).
BORN_REFERENCE_OBSERVABLES = ("pair", "flux", "exact")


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
    observable: str = "pair",
) -> np.ndarray:
    """``(N, 3, 3)`` raw Born tensors (``eps_inf = 1``, the model's own sign).

    ``observable`` is ``"pair"`` (default, the engine's historical tensor),
    ``"flux"`` (the dipole derivative; compare this one with DFPT) or
    ``"exact"`` (``"flux"`` plus the projection's centroid term): see the
    module docstring.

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
        raise ValueError("Born charges need a MACELR (a model with a charge head)")
    n = len(atoms)
    m = n if n_atoms is None else index(n_atoms)
    rows = index(rows_per_backward)
    if not 1 <= m <= n:
        raise ValueError(f"n_atoms must be between 1 and {n}, got {m}")
    if rows < 1:
        raise ValueError("rows_per_backward must be positive")
    if observable not in BORN_REFERENCE_OBSERVABLES:
        raise ValueError(
            f"observable must be one of {BORN_REFERENCE_OBSERVABLES}, got {observable!r}"
        )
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
        column_sum = torch.zeros((m, 3), dtype=dtype, device=device)  # S_i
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
            # J[j, i, b] = d raw_j / d r_{i,b}. Flux term: neighbours' charges
            # respond to atom i moving; the pair form averages it with its mirror.
            weight = 0.5 if observable == "pair" else 1.0
            born += weight * torch.einsum(
                "ija,jib->iab", delta[:, start:stop], g[:, :m]
            )
            if observable == "pair" and start < m:
                end = min(stop, m)
                born[start:end] += 0.5 * torch.einsum(
                    "ija,ijb->iab", delta[start:end], g[: end - start]
                )
            if observable == "exact":
                column_sum += g[:, :m].sum(0)
        if observable == "exact":
            born -= torch.einsum("ia,ib->iab", delta.sum(1) / n, column_sum)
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

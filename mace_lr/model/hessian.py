# SPDX-License-Identifier: LGPL-3.0-or-later
"""Hessians of a MACELR energy, short-range and long-range parts separately.

MACE computes a Hessian as a second autograd pass over the forces, ``torch.vmap``
over the rows of a ``3N x 3N`` identity (``mace.modules.utils.compute_hessians_vmap``).
That works for the short-range network (pure MACE ops) and fails through the
long-range path on this stack: nvalchemiops registers no vmap batching rules
for its warp ops, and the charge path trips TorchScript's batching ("Cannot
access data pointer of Tensor that doesn't have storage"). nvalchemiops does
register a double backward for every op on the PME / Ewald / slab energy
paths (``_warp_op_helpers.register_warp_op_chain``), so one backward per row
works; that is what the long-range part uses here: ``3N`` backward passes
through the charge head and the kernels, exact to the kernels' second-order
accuracy. Third derivatives are not available (the double-backward ops have
no autograd of their own).

Layout is MACE's: ``[3N, N, 3]`` with row ``i`` = ``d(-F_flat[i]) / d positions``;
``hessian_matrix`` turns it into the ``(3N, 3N)`` matrix. The Hessian is taken
with respect to the positions leaf, at fixed cell: a strained cell (virials /
stress) is refused by the model because nvalchemiops' ``d/dR`` of ``dE/dq``
with a cell that requires grad is ~3e-5 off (docs/upstream.md).
"""

from __future__ import annotations

import torch
from mace.modules.utils import compute_hessians_vmap


def hessian_rows(forces: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """``[3N, N, 3]`` Hessian from forces that carry a graph, one backward per row.

    MACE's ``compute_hessians_loop`` with two differences: an unused row (an
    atom with no path to the energy) is zero instead of an error, and nothing
    is created in the default dtype.
    """
    flat = forces.reshape(-1)
    hessian = positions.new_zeros((flat.numel(), *positions.shape))
    if not flat.requires_grad:
        return hessian
    last = flat.shape[0] - 1
    for i in range(flat.shape[0]):
        (row,) = torch.autograd.grad(
            -flat[i],
            positions,
            retain_graph=i < last,
            create_graph=False,
            allow_unused=True,
        )
        if row is not None:
            hessian[i] = row.detach()
    return hessian


def lr_hessians(
    energy_sr: torch.Tensor, energy_lr: torch.Tensor, positions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Short-range and long-range Hessians, ``[3N, N, 3]`` each.

    ``energy_sr`` / ``energy_lr`` are per-graph energies connected to
    ``positions``; their sum is contracted with a uniform cotangent, so the
    long-range part never takes nvalchemiops' per-atom Ewald double backward
    (wrong upstream for a non-uniform cotangent; see tests/test_lr_term.py).
    """
    forces = []
    for energy in (energy_sr, energy_lr):
        gradient = None
        if energy.requires_grad:
            (gradient,) = torch.autograd.grad(
                energy.sum(),
                positions,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )
        forces.append(torch.zeros_like(positions) if gradient is None else -gradient)
    f_sr, f_lr = forces
    # MACE's vectorised helper requires a position-dependent force graph,
    # including for constant forces and position-independent energies.
    h_sr = compute_hessians_vmap(f_sr + positions * 0.0, positions)
    h_lr = hessian_rows(f_lr, positions)
    return h_sr.to(positions.dtype), h_lr


def hessian_matrix(hessian) -> torch.Tensor:
    """``[3N, N, 3]`` (MACE's layout) to the ``(3N, 3N)`` matrix; accepts numpy too."""
    h = torch.as_tensor(hessian)
    n3 = h.shape[0]
    return h.reshape(n3, n3)

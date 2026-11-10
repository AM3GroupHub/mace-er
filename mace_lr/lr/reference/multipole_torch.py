r"""Differentiable pure-torch sums for charges plus point dipoles, in e^2/A (k_e = 1).

The charge-and-dipole generalisation of :mod:`ewald_torch`, for the latent
dipoles and the induced terms of docs/multipoles.md. Each function returns the
per-atom energy together with the potential and the field at the atoms,

.. math::
    \Phi_i = \frac{\partial E}{\partial q_i}, \qquad
    \mathbf E_i = -\frac{\partial E}{\partial \mathbf u_i},

computed explicitly from the same sums (not by autograd), so every derivative
of every output exists to any order. The energy is homogeneous of degree two
in ``(q, u)``, and the per-atom split is Euler's,
``e_i = ½ (q_i Φ_i − u_i·E_i)`` (the slab term excepted, see there), which
for ``u = 0`` is exactly the split of the charge-only functions.

* :func:`multipole_reciprocal` -- the explicit k-sum ``recip - self -
  background`` with :math:`S(k) = \sum_j (q_j + i k\cdot u_j) e^{ik\cdot r_j}`.
* :func:`multipole_slab_correction` -- Yeh-Berkowitz with the Ballenegger
  term, with the dipoles in the moments.
* :func:`isolated_multipole` -- the infinite-volume limit of the same smooth
  ``erf(alpha r)/r`` kernel over all pairs (the paper's Eqs. 32-34).

Nothing here imports nvalchemiops, MACE or e3nn.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from .ewald_torch import _k_vectors, open_axis_normal

__all__ = [
    "MultipoleTerms",
    "batched_multipole_reciprocal",
    "erf_pair_kernels",
    "isolated_multipole",
    "multipole_reciprocal",
    "multipole_slab_correction",
]

_SQRT_PI = math.sqrt(math.pi)

#: Below this x^2 = (alpha r)^2 the pair kernels are evaluated from their
#: Taylor series. The analytic B1 and B2 lose digits to cancellation as
#: x -> 0 (B2 by about x^-4); with the series below x^2 = 1, both branches
#: stay at round-off in float64 and within ~1e-6 in float32.
_SERIES_X2 = 1.0
#: Terms kept: the first neglected one is below 1/19! = 8e-18 at x^2 = 1.
_SERIES_TERMS = 18


class MultipoleTerms(NamedTuple):
    """Per-atom ``energy`` (N,), ``potential`` (N,) and ``field`` (N, 3)."""

    energy: torch.Tensor
    potential: torch.Tensor
    field: torch.Tensor


def _check(positions, charges, dipoles):
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must be (N, 3), got {tuple(positions.shape)}")
    n = positions.shape[0]
    if charges.shape != (n,):
        raise ValueError(f"charges must be (N,), got {tuple(charges.shape)}")
    if dipoles is None:
        return torch.zeros_like(positions)
    if dipoles.shape != (n, 3):
        raise ValueError(f"dipoles must be (N, 3), got {tuple(dipoles.shape)}")
    return dipoles


def _euler_energy(charges, dipoles, potential, field):
    return 0.5 * (charges * potential - (dipoles * field).sum(-1))


def multipole_reciprocal(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    cell: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    background: bool = True,
) -> MultipoleTerms:
    r"""``recip - self - background`` for one periodic graph, with Φ and E.

    .. math::
        E = \frac{2\pi}{V}\sum_{0<|k|\le k_c}\frac{e^{-k^2/4\alpha^2}}{k^2}|S(k)|^2
            - \sum_i\Big[\frac{\alpha}{\sqrt\pi}q_i^2
            + \frac{2\alpha^3}{3\sqrt\pi}|u_i|^2\Big] - \frac{\pi Q^2}{2\alpha^2 V}

    The potential and field include every periodic image, the atom's own
    images too, and the derivatives of the self and background terms:
    ``−(2α/√π) q_i − πQ/(α²V)`` in Φ_i and ``+(4α³/(3√π)) u_i`` in E_i.
    Differentiable in positions, moments and cell (the k-vectors are built
    from the cell inside).
    """
    dipoles = _check(positions, charges, dipoles)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {tuple(cell.shape)}")
    volume = torch.linalg.det(cell).abs()
    k, k2 = _k_vectors(cell, k_cutoff)
    weights = torch.exp(-k2 / (4.0 * alpha**2)) / k2  # (K,)
    phase = positions @ k.T  # (N, K)
    cos, sin = torch.cos(phase), torch.sin(phase)
    k_dot_u = dipoles @ k.T  # (N, K)
    re_s = (charges[:, None] * cos - k_dot_u * sin).sum(dim=0)
    im_s = (charges[:, None] * sin + k_dot_u * cos).sum(dim=0)
    a, b = weights * re_s, weights * im_s
    prefactor = 4.0 * math.pi / volume
    # Phi_i = (4 pi / V) sum_k w Re[S e^{-ik r_i}],
    # E_i  = (4 pi / V) sum_k w k Im[S* e^{ik r_i}]
    potential = prefactor * (cos @ a + sin @ b)
    field = prefactor * ((sin * a - cos * b) @ k)
    potential = potential - (2.0 * alpha / _SQRT_PI) * charges
    field = field + (4.0 * alpha**3 / (3.0 * _SQRT_PI)) * dipoles
    if background:
        potential = potential - math.pi * charges.sum() / (alpha**2 * volume)
    return MultipoleTerms(
        _euler_energy(charges, dipoles, potential, field), potential, field
    )


def batched_multipole_reciprocal(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    cell: torch.Tensor,
    batch: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    num_graphs: int | None = None,
    background: bool = True,
) -> MultipoleTerms:
    """:func:`multipole_reciprocal` for a batch of graphs with cells (B, 3, 3)."""
    dipoles = _check(positions, charges, dipoles)
    cell = cell.reshape(-1, 3, 3)
    num_graphs = cell.shape[0] if num_graphs is None else num_graphs
    energy = torch.zeros_like(charges)
    potential = torch.zeros_like(charges)
    field = torch.zeros_like(positions)
    for g in range(num_graphs):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        part = multipole_reciprocal(
            positions[idx],
            charges[idx],
            dipoles[idx],
            cell[g],
            alpha,
            k_cutoff,
            background=background,
        )
        energy = energy.index_add(0, idx, part.energy)
        potential = potential.index_add(0, idx, part.potential)
        field = field.index_add(0, idx, part.field)
    return MultipoleTerms(energy, potential, field)


def multipole_slab_correction(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    cell: torch.Tensor,
    open_axis: int,
) -> MultipoleTerms:
    r"""Yeh-Berkowitz slab correction with dipoles, one graph.

    .. math::
        E_{YB} = \frac{2\pi}{V}\Big[M_n^2 - Q\sum_i (q_i z_i^2 + 2 z_i u_{i,n})
                 - \frac{Q^2 L_n^2}{12}\Big],
        \qquad M_n = \sum_i (q_i z_i + u_{i,n})

    with ``z_i = r_i·n̂`` and ``u_{i,n} = u_i·n̂``: Ballenegger, Arnold and
    Cerdà's Eq. 29 with the first and second moments of the charge
    distribution taken over the dipoles too (a point dipole adds ``u_n`` to
    the first and ``2 z u_n`` to the second). Raw, unwrapped normal
    coordinates, as in :func:`~ewald_torch.slab_correction_per_atom`.

    The field is the uniform depolarising field ``−(4π/V)(M_n − Q z_i) n̂``.
    The per-atom split, ``(2π/V)[(q_i z_i + u_{i,n}) M_n − Q (q_i z_i² + 2 z_i
    u_{i,n}) − q_i Q L_n²/12]``, is the charge-only one's (not Euler's): at
    ``u = 0`` it is that function's output.
    """
    dipoles = _check(positions, charges, dipoles)
    normal = open_axis_normal(cell, open_axis)
    z = positions @ normal
    u_n = dipoles @ normal
    length = (cell[open_axis] * normal).sum()
    volume = torch.linalg.det(cell).abs()
    total_charge = charges.sum()
    first = charges * z + u_n
    second = charges * z**2 + 2.0 * z * u_n
    moment = first.sum()
    scale = 2.0 * math.pi / volume
    energy = scale * (
        first * moment
        - total_charge * second
        - charges * total_charge * length**2 / 12.0
    )
    potential = scale * (
        2.0 * moment * z
        - second.sum()
        - total_charge * z**2
        - total_charge * length**2 / 6.0
    )
    field = (-2.0 * scale * (moment - total_charge * z))[:, None] * normal
    return MultipoleTerms(energy, potential, field)


def _series(x2: torch.Tensor, order: int) -> torch.Tensor:
    r"""``Σ_n 2^l (−1)^n x^{2n} / (n! (2n + 2l + 1))`` by Horner, ``l = order``."""
    coeffs = [
        (2.0**order) * (-1.0) ** n / (math.factorial(n) * (2 * n + 2 * order + 1))
        for n in range(_SERIES_TERMS)
    ]
    out = torch.full_like(x2, coeffs[-1])
    for c in reversed(coeffs[:-1]):
        out = out * x2 + c
    return out


def erf_pair_kernels(
    r2: torch.Tensor, alpha: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r"""The smooth pair kernels ``B0, B1, B2`` of ``erf(αr)/r`` at ``r² = r2``.

    ``B0 = erf(αr)/r``, ``B1 = −(1/r) dB0/dr = [B0 − (2α/√π) e^{−α²r²}]/r²``,
    ``B2 = −(1/r) dB1/dr = [3 B1 − (4α³/√π) e^{−α²r²}]/r²`` (the paper's
    ``f_qq``, ``s1``, ``s2/r²``, Eqs. 32-34). Below
    ``(αr)² = 1`` all three come from their Taylor series,
    ``B_l = α^{2l+1} (2/√π) Σ_n 2^l (−1)^n (αr)^{2n} / (n! (2n+2l+1))``,
    so they are finite, with finite derivatives of every order, at r = 0.
    """
    x2 = alpha**2 * r2
    small = x2 < _SERIES_X2
    safe_r2 = torch.where(small, torch.ones_like(r2), r2)
    safe_r = torch.sqrt(safe_r2)
    gauss = torch.exp(-(alpha**2) * safe_r2)
    b0 = torch.erf(alpha * safe_r) / safe_r
    b1 = (b0 - (2.0 * alpha / _SQRT_PI) * gauss) / safe_r2
    b2 = (3.0 * b1 - (4.0 * alpha**3 / _SQRT_PI) * gauss) / safe_r2
    two_over_sqrt_pi = 2.0 / _SQRT_PI
    s0 = alpha * two_over_sqrt_pi * _series(x2, 0)
    s1 = alpha**3 * two_over_sqrt_pi * _series(x2, 1)
    s2 = alpha**5 * two_over_sqrt_pi * _series(x2, 2)
    return (
        torch.where(small, s0, b0),
        torch.where(small, s1, b1),
        torch.where(small, s2, b2),
    )


def isolated_multipole(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    alpha: float,
    batch: torch.Tensor | None = None,
) -> MultipoleTerms:
    r"""The smooth ``erf(αr)/r`` interaction of charges and dipoles over all pairs.

    With ``r = r_j − r_i``:

    .. math::
        \Phi_i = \sum_{j\ne i} [q_j B_0 - B_1\, u_j\cdot r], \qquad
        \mathbf E_i = \sum_{j\ne i} [-q_j B_1 r + B_2 (u_j\cdot r)\, r - B_1 u_j]

    over pairs in the same graph. Dense O(N²) with ``(N, N, 3)``
    intermediates; no self term, no images, no cutoff. The infinite-volume
    limit of :func:`multipole_reciprocal` for a neutral cluster.
    """
    dipoles = _check(positions, charges, dipoles)
    n = positions.shape[0]
    if n == 0:
        return MultipoleTerms(charges, charges, positions)
    delta = positions.unsqueeze(0) - positions.unsqueeze(1)  # [i, j] = r_j - r_i
    r2 = (delta * delta).sum(-1)
    active = ~torch.eye(n, dtype=torch.bool, device=positions.device)
    if batch is not None:
        active = active & (batch.unsqueeze(1) == batch.unsqueeze(0))
    b0, b1, b2 = erf_pair_kernels(torch.where(active, r2, torch.zeros_like(r2)), alpha)
    zero = torch.zeros_like(r2)
    b0, b1, b2 = (torch.where(active, b, zero) for b in (b0, b1, b2))
    u_dot_r = (delta * dipoles.unsqueeze(0)).sum(-1)  # [i, j] = u_j . r
    potential = b0 @ charges - (b1 * u_dot_r).sum(1)
    field = (
        -((b1 * charges.unsqueeze(0)).unsqueeze(-1) * delta).sum(1)
        + ((b2 * u_dot_r).unsqueeze(-1) * delta).sum(1)
        - b1 @ dipoles
    )
    return MultipoleTerms(
        _euler_energy(charges, dipoles, potential, field), potential, field
    )

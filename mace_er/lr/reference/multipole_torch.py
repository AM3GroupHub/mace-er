r"""Differentiable pure-torch sums for charges, point dipoles and point quadrupoles,
in e^2/A (k_e = 1).

The multipole generalisation of :mod:`ewald_torch`, for the latent dipoles and
quadrupoles and the induced terms of docs/multipoles.md. Each function returns
the per-atom energy together with the potential, the field and (with
quadrupoles) the field gradient at the atoms,

.. math::
    \Phi_i = \frac{\partial E}{\partial q_i}, \qquad
    \mathbf E_i = -\frac{\partial E}{\partial \mathbf u_i}, \qquad
    \nabla\mathbf E_i = -2\,\frac{\partial E}{\partial Q_i},

computed explicitly from the same sums (not by autograd), so every derivative
of every output exists to any order. ``Q`` is the paper's traceless second
moment, ``Q = ∫ (r r − r²/3 I) ρ`` (Kim et al., arXiv:2605.05746, Eq. 6, no
Buckingham factor 3/2); every function projects what it is given onto the
symmetric traceless part, and ``∇E`` is reported as its traceless part, the
only part a traceless ``Q`` couples to. The energy is homogeneous of degree
two in ``(q, u, Q)``, and the per-atom split is Euler's,
``e_i = ½ (q_i Φ_i − u_i·E_i − ½ Q_i:∇E_i)`` (the slab term excepted, see
there), which for ``u = Q = 0`` is exactly the split of the charge-only
functions.

* :func:`multipole_reciprocal` -- the explicit k-sum ``recip - self -
  background`` with
  :math:`S(k) = \sum_j (q_j + i k\cdot u_j - \tfrac12 k\cdot Q_j\cdot k) e^{ik\cdot r_j}`.
* :func:`multipole_slab_correction` -- Yeh-Berkowitz with the Ballenegger
  term, with the dipoles and quadrupoles in the moments.
* :func:`isolated_multipole` -- the infinite-volume limit of the same smooth
  ``erf(alpha r)/r`` kernel over all pairs (the paper's Eqs. 32-34).

Without quadrupoles (``quadrupoles=None``) every function runs exactly the
arithmetic it ran before they existed and returns ``field_gradient=None``.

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
    "quadrupole_self_coefficient",
    "traceless",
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
    """Per-atom ``energy`` (N,), ``potential`` (N,), ``field`` (N, 3) and,
    with quadrupoles, the traceless ``field_gradient`` (N, 3, 3), else None."""

    energy: torch.Tensor
    potential: torch.Tensor
    field: torch.Tensor
    field_gradient: torch.Tensor | None = None


def traceless(quadrupoles: torch.Tensor) -> torch.Tensor:
    """The symmetric traceless part of ``(N, 3, 3)`` tensors."""
    sym = 0.5 * (quadrupoles + quadrupoles.transpose(-1, -2))
    trace = sym.diagonal(dim1=-2, dim2=-1).sum(-1)
    eye = torch.eye(3, dtype=sym.dtype, device=sym.device)
    return sym - (trace / 3.0)[..., None, None] * eye


def quadrupole_self_coefficient(alpha: float) -> float:
    r"""``2α⁵/(5√π)``: the self energy of a point quadrupole per ``‖Q‖²``
    (paper Methods, ``(∇_a E_b)^self = −8a⁵/(5√π) Q_ab``; LES ``ewald.py:361``)."""
    return 2.0 * alpha**5 / (5.0 * _SQRT_PI)


def _check(positions, charges, dipoles, quadrupoles=None):
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must be (N, 3), got {tuple(positions.shape)}")
    n = positions.shape[0]
    if charges.shape != (n,):
        raise ValueError(f"charges must be (N,), got {tuple(charges.shape)}")
    if quadrupoles is not None and quadrupoles.shape != (n, 3, 3):
        raise ValueError(
            f"quadrupoles must be (N, 3, 3), got {tuple(quadrupoles.shape)}"
        )
    if dipoles is None:
        return torch.zeros_like(positions)
    if dipoles.shape != (n, 3):
        raise ValueError(f"dipoles must be (N, 3), got {tuple(dipoles.shape)}")
    return dipoles


def _euler_energy(charges, dipoles, potential, field, quadrupoles=None, gradient=None):
    energy = 0.5 * (charges * potential - (dipoles * field).sum(-1))
    if quadrupoles is not None:
        energy = energy - 0.25 * (quadrupoles * gradient).sum((-1, -2))
    return energy


def multipole_reciprocal(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    cell: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    background: bool = True,
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    r"""``recip - self - background`` for one periodic graph, with Φ, E and ∇E.

    .. math::
        E = \frac{2\pi}{V}\sum_{0<|k|\le k_c}\frac{e^{-k^2/4\alpha^2}}{k^2}|S(k)|^2
            - \sum_i\Big[\frac{\alpha}{\sqrt\pi}q_i^2
            + \frac{2\alpha^3}{3\sqrt\pi}|u_i|^2
            + \frac{2\alpha^5}{5\sqrt\pi}\lVert Q_i\rVert^2\Big]
            - \frac{\pi Q^2}{2\alpha^2 V}

    The potential, field and field gradient include every periodic image,
    the atom's own images too, and the derivatives of the self and
    background terms: ``−(2α/√π) q_i − πQ/(α²V)`` in Φ_i,
    ``+(4α³/(3√π)) u_i`` in E_i and ``+(8α⁵/(5√π)) Q_i`` in ∇E_i. A traceless
    ``Q`` has no k = 0 term, so the background is the charges' alone.
    Differentiable in positions, moments and cell (the k-vectors are built
    from the cell inside).
    """
    dipoles = _check(positions, charges, dipoles, quadrupoles)
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {tuple(cell.shape)}")
    volume = torch.linalg.det(cell).abs()
    k, k2 = _k_vectors(cell, k_cutoff)
    weights = torch.exp(-k2 / (4.0 * alpha**2)) / k2  # (K,)
    phase = positions @ k.T  # (N, K)
    cos, sin = torch.cos(phase), torch.sin(phase)
    k_dot_u = dipoles @ k.T  # (N, K)
    if quadrupoles is None:
        # the expressions of before quadrupoles, so that charge-and-dipole
        # results and their derivatives stay bit for bit
        re_s = (charges[:, None] * cos - k_dot_u * sin).sum(dim=0)
        im_s = (charges[:, None] * sin + k_dot_u * cos).sum(dim=0)
    else:
        quadrupoles = traceless(quadrupoles)
        k_q_k = torch.einsum("ka,nab,kb->nk", k, quadrupoles, k)  # (N, K)
        source = charges[:, None] - 0.5 * k_q_k
        re_s = (source * cos - k_dot_u * sin).sum(dim=0)
        im_s = (source * sin + k_dot_u * cos).sum(dim=0)
    a, b = weights * re_s, weights * im_s
    prefactor = 4.0 * math.pi / volume
    # Phi_i = (4 pi / V) sum_k w Re[S e^{-ik r_i}],
    # E_i  = (4 pi / V) sum_k w k Im[S* e^{ik r_i}],
    # grad E_i = (4 pi / V) sum_k w k k Re[S e^{-ik r_i}]  (= -2 dE/dQ_i)
    potential = prefactor * (cos @ a + sin @ b)
    field = prefactor * ((sin * a - cos * b) @ k)
    potential = potential - (2.0 * alpha / _SQRT_PI) * charges
    field = field + (4.0 * alpha**3 / (3.0 * _SQRT_PI)) * dipoles
    if background:
        potential = potential - math.pi * charges.sum() / (alpha**2 * volume)
    if quadrupoles is None:
        return MultipoleTerms(
            _euler_energy(charges, dipoles, potential, field), potential, field
        )
    real_part = cos * a + sin * b  # (N, K)
    gradient = prefactor * torch.einsum("nk,ka,kb->nab", real_part, k, k)
    gradient = (
        traceless(gradient) + (4.0 * quadrupole_self_coefficient(alpha)) * quadrupoles
    )
    return MultipoleTerms(
        _euler_energy(charges, dipoles, potential, field, quadrupoles, gradient),
        potential,
        field,
        gradient,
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
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    """:func:`multipole_reciprocal` for a batch of graphs with cells (B, 3, 3)."""
    dipoles = _check(positions, charges, dipoles, quadrupoles)
    cell = cell.reshape(-1, 3, 3)
    num_graphs = cell.shape[0] if num_graphs is None else num_graphs
    energy = torch.zeros_like(charges)
    potential = torch.zeros_like(charges)
    field = torch.zeros_like(positions)
    gradient = None
    if quadrupoles is not None:
        gradient = torch.zeros_like(quadrupoles)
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
            quadrupoles=None if quadrupoles is None else quadrupoles[idx],
        )
        energy = energy.index_add(0, idx, part.energy)
        potential = potential.index_add(0, idx, part.potential)
        field = field.index_add(0, idx, part.field)
        if gradient is not None:
            gradient = gradient.index_add(0, idx, part.field_gradient)
    return MultipoleTerms(energy, potential, field, gradient)


def multipole_slab_correction(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    cell: torch.Tensor,
    open_axis: int,
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    r"""Yeh-Berkowitz slab correction with dipoles and quadrupoles, one graph.

    .. math::
        E_{YB} = \frac{2\pi}{V}\Big[M_n^2 - Q\sum_i (q_i z_i^2 + 2 z_i u_{i,n}
                 + Q_{i,nn}) - \frac{Q^2 L_n^2}{12}\Big],
        \qquad M_n = \sum_i (q_i z_i + u_{i,n})

    with ``z_i = r_i·n̂``, ``u_{i,n} = u_i·n̂`` and ``Q_{i,nn} = n̂·Q_i·n̂``:
    Ballenegger, Arnold and Cerdà's Eq. 29 with the first and second moments
    of the charge distribution taken over the dipoles and quadrupoles too (a
    point dipole adds ``u_n`` to the first and ``2 z u_n`` to the second, a
    point quadrupole ``Q_nn`` to the second only). Raw, unwrapped normal
    coordinates, as in :func:`~ewald_torch.slab_correction_per_atom`.

    The field is the uniform depolarising field ``−(4π/V)(M_n − Q z_i) n̂``;
    the field gradient the traceless part of ``(4π/V) Q n̂ n̂``. The per-atom
    split, ``(2π/V)[(q_i z_i + u_{i,n}) M_n − Q (q_i z_i² + 2 z_i u_{i,n} +
    Q_{i,nn}) − q_i Q L_n²/12]``, is the charge-only one's (not Euler's): at
    ``u = Q = 0`` it is that function's output.
    """
    dipoles = _check(positions, charges, dipoles, quadrupoles)
    normal = open_axis_normal(cell, open_axis)
    z = positions @ normal
    u_n = dipoles @ normal
    length = (cell[open_axis] * normal).sum()
    volume = torch.linalg.det(cell).abs()
    total_charge = charges.sum()
    first = charges * z + u_n
    second = charges * z**2 + 2.0 * z * u_n
    if quadrupoles is not None:
        quadrupoles = traceless(quadrupoles)
        second = second + torch.einsum("a,nab,b->n", normal, quadrupoles, normal)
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
    if quadrupoles is None:
        return MultipoleTerms(energy, potential, field)
    nn = traceless((normal[:, None] * normal[None, :]).unsqueeze(0))
    gradient = (2.0 * scale * total_charge) * nn.expand_as(quadrupoles)
    return MultipoleTerms(energy, potential, field, gradient)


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
    r2: torch.Tensor, alpha: float, max_order: int = 2
) -> tuple[torch.Tensor, ...]:
    r"""The smooth pair kernels ``B0 … B_max_order`` of ``erf(αr)/r`` at ``r² = r2``.

    ``B0 = erf(αr)/r`` and ``B_l = −(1/r) dB_{l−1}/dr``, so
    ``B_l = [(2l − 1) B_{l−1} − (2^l α^{2l−1}/√π) e^{−α²r²}]/r²``:
    ``B1 = [B0 − (2α/√π) g]/r²``, ``B2 = [3 B1 − (4α³/√π) g]/r²``,
    ``B3 = [5 B2 − (8α⁵/√π) g]/r²``, ``B4 = [7 B3 − (16α⁷/√π) g]/r²``
    (the paper's ``f_qq``, ``s1``, ``s2/r²``, Eqs. 32-34, and their next two).
    Below ``(αr)² = 1`` all come from their Taylor series,
    ``B_l = α^{2l+1} (2/√π) Σ_n 2^l (−1)^n (αr)^{2n} / (n! (2n+2l+1))``,
    so they are finite, with finite derivatives of every order, at r = 0.
    Returns ``max_order + 1`` tensors (default three: B0, B1, B2).
    """
    x2 = alpha**2 * r2
    small = x2 < _SERIES_X2
    safe_r2 = torch.where(small, torch.ones_like(r2), r2)
    safe_r = torch.sqrt(safe_r2)
    gauss = torch.exp(-(alpha**2) * safe_r2)
    # B0-B2 and their series exactly as before B3 and B4 existed, so that the
    # charge-and-dipole sums and their derivatives stay bit for bit
    b0 = torch.erf(alpha * safe_r) / safe_r
    b1 = (b0 - (2.0 * alpha / _SQRT_PI) * gauss) / safe_r2
    b2 = (3.0 * b1 - (4.0 * alpha**3 / _SQRT_PI) * gauss) / safe_r2
    analytic = [b0, b1, b2]
    for order in range(3, max_order + 1):
        coeff = (2.0**order) * alpha ** (2 * order - 1) / _SQRT_PI
        analytic.append(((2 * order - 1) * analytic[-1] - coeff * gauss) / safe_r2)
    two_over_sqrt_pi = 2.0 / _SQRT_PI
    s0 = alpha * two_over_sqrt_pi * _series(x2, 0)
    s1 = alpha**3 * two_over_sqrt_pi * _series(x2, 1)
    s2 = alpha**5 * two_over_sqrt_pi * _series(x2, 2)
    series = [s0, s1, s2] + [
        alpha ** (2 * order + 1) * two_over_sqrt_pi * _series(x2, order)
        for order in range(3, max_order + 1)
    ]
    return tuple(
        torch.where(small, series[order], analytic[order])
        for order in range(max_order + 1)
    )


def isolated_multipole(
    positions: torch.Tensor,
    charges: torch.Tensor,
    dipoles: torch.Tensor | None,
    alpha: float,
    batch: torch.Tensor | None = None,
    quadrupoles: torch.Tensor | None = None,
) -> MultipoleTerms:
    r"""The smooth ``erf(αr)/r`` interaction of charges, dipoles and quadrupoles
    over all pairs.

    With ``r = r_j − r_i`` (the paper's Methods pair tensors, contracted):

    .. math::
        \Phi_i = \sum_{j\ne i} [q_j B_0 - B_1\, u_j\cdot r
                 + \tfrac12 B_2\, r\cdot Q_j\cdot r], \\
        \mathbf E_i = \sum_{j\ne i} [-q_j B_1 r + B_2 (u_j\cdot r)\, r - B_1 u_j
                 - \tfrac12 B_3 (r\cdot Q_j\cdot r)\, r + B_2\, Q_j r], \\
        \nabla\mathbf E_i = -\sum_{j\ne i} [q_j (B_2\, r r - B_1 I)
                 - B_3 (u_j\cdot r)\, r r + B_2 (u_j r + r u_j + (u_j\cdot r) I) \\
                 + \tfrac12 B_4 (r\cdot Q_j\cdot r)\, r r
                 - B_3 (Q_j r\, r + r\, Q_j r + \tfrac12 (r\cdot Q_j\cdot r) I)
                 + B_2 Q_j]

    over pairs in the same graph (``∇E`` then reduced to its traceless part).
    Dense O(N²) with ``(N, N, 3, 3)`` intermediates when quadrupoles are
    given; no self term, no images, no cutoff. The infinite-volume limit of
    :func:`multipole_reciprocal` for a neutral cluster.
    """
    dipoles = _check(positions, charges, dipoles, quadrupoles)
    n = positions.shape[0]
    if n == 0:
        if quadrupoles is None:
            return MultipoleTerms(charges, charges, positions)
        return MultipoleTerms(charges, charges, positions, quadrupoles)
    delta = positions.unsqueeze(0) - positions.unsqueeze(1)  # [i, j] = r_j - r_i
    r2 = (delta * delta).sum(-1)
    active = ~torch.eye(n, dtype=torch.bool, device=positions.device)
    if batch is not None:
        active = active & (batch.unsqueeze(1) == batch.unsqueeze(0))
    max_order = 2 if quadrupoles is None else 4
    kernels = erf_pair_kernels(
        torch.where(active, r2, torch.zeros_like(r2)), alpha, max_order
    )
    zero = torch.zeros_like(r2)
    kernels = [torch.where(active, b, zero) for b in kernels]
    b0, b1, b2 = kernels[:3]
    u_dot_r = (delta * dipoles.unsqueeze(0)).sum(-1)  # [i, j] = u_j . r
    potential = b0 @ charges - (b1 * u_dot_r).sum(1)
    field = (
        -((b1 * charges.unsqueeze(0)).unsqueeze(-1) * delta).sum(1)
        + ((b2 * u_dot_r).unsqueeze(-1) * delta).sum(1)
        - b1 @ dipoles
    )
    if quadrupoles is None:
        return MultipoleTerms(
            _euler_energy(charges, dipoles, potential, field), potential, field
        )
    b3, b4 = kernels[3], kernels[4]
    quadrupoles = traceless(quadrupoles)
    q_r = torch.einsum("jab,ijb->ija", quadrupoles, delta)  # [i, j] = Q_j r
    r_q_r = (q_r * delta).sum(-1)  # [i, j] = r . Q_j . r
    potential = potential + 0.5 * (b2 * r_q_r).sum(1)
    field = (
        field
        - 0.5 * ((b3 * r_q_r).unsqueeze(-1) * delta).sum(1)
        + (b2.unsqueeze(-1) * q_r).sum(1)
    )
    rr = delta.unsqueeze(-1) * delta.unsqueeze(-2)  # (N, N, 3, 3)
    eye = torch.eye(3, dtype=positions.dtype, device=positions.device)
    u_r = dipoles.unsqueeze(0).unsqueeze(-1) * delta.unsqueeze(-2)  # [i, j] = u_j r
    qr_r = q_r.unsqueeze(-1) * delta.unsqueeze(-2)  # [i, j] = (Q_j r) r
    scalar_rr = (
        (b2 * charges.unsqueeze(0)) - b3 * u_dot_r + 0.5 * b4 * r_q_r
    )  # multiplies r r
    scalar_eye = (
        -(b1 * charges.unsqueeze(0)) + b2 * u_dot_r - 0.5 * b3 * r_q_r
    )  # multiplies I
    half_gradient = (
        (scalar_rr.unsqueeze(-1).unsqueeze(-1) * rr).sum(1)
        + scalar_eye.sum(1)[:, None, None] * eye
        + (b2.unsqueeze(-1).unsqueeze(-1) * (u_r + u_r.transpose(-1, -2))).sum(1)
        - (b3.unsqueeze(-1).unsqueeze(-1) * (qr_r + qr_r.transpose(-1, -2))).sum(1)
        + torch.einsum("ij,jab->iab", b2, quadrupoles)
    )  # = ∇∇Φ_i
    gradient = -traceless(half_gradient)
    return MultipoleTerms(
        _euler_energy(charges, dipoles, potential, field, quadrupoles, gradient),
        potential,
        field,
        gradient,
    )

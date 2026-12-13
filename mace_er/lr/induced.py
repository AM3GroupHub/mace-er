r"""Induced charges and induced dipoles: the paper's linear response (docs/multipoles.md).

Given the potential ``Φ_i`` and field ``E_i`` of the fixed latent moments at
each atom, the inverse hardness ``κ_i`` and the polarizability ``α_i``:

.. math::
    \Delta q_i = -\kappa_i (\Phi_i - \mu_g), \quad
    U_{iq} = -\tfrac12 \sum_i \kappa_i (\Phi_i - \mu_g)^2, \quad
    \mu_g = \frac{\sum_{j\in g}\kappa_j\Phi_j}{\sum_{j\in g}\kappa_j}

(the minimum of Eq. 16's energy under ``Σ_{i∈g} Δq_i = 0``; ``neutral=False``
gives the paper's ``Δq = −κΦ``, ``μ_g = 0``), and

.. math::
    \Delta\mathbf u_i = \alpha_i \mathbf E_i, \qquad
    U_{iu} = -\tfrac12 \sum_i \mathbf E_i\cdot\alpha_i\mathbf E_i

(Eqs. 19–21). Non-self-consistent: the induced moments respond to the field
of the fixed moments only and do not enter it. Units: Φ in V, E in V/A, κ in
e/V, α in e·A²/V; energies in eV.
"""

from __future__ import annotations

from typing import Any

import torch

__all__ = [
    "dielectric_scaling",
    "frame_polarizability",
    "induced_charges",
    "induced_dipoles",
]


def induced_charges(
    potential: torch.Tensor,
    kappa: torch.Tensor,
    batch: torch.Tensor,
    num_graphs: int,
    neutral: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Δq (N,), per-atom U_iq (N,))``; with ``neutral`` each graph's ``Σ Δq`` is 0.

    A graph whose ``κ`` are all zero gets ``Δq = 0``. The neutral form needs
    ``κ ≥ 0`` (the model squares its readout), so that ``Σ κ`` vanishes only
    when every ``κ`` does.
    """
    shifted = potential
    if neutral:
        batch = batch.to(torch.long)
        zeros = torch.zeros(num_graphs, dtype=potential.dtype, device=potential.device)
        weight = zeros.index_add(0, batch, kappa)
        weighted = zeros.index_add(0, batch, kappa * potential)
        nonzero = weight != 0
        mean = torch.where(
            nonzero, weighted / torch.where(nonzero, weight, torch.ones_like(weight)), 0
        )
        shifted = potential - mean[batch]
    return -kappa * shifted, -0.5 * kappa * shifted**2


def induced_dipoles(
    field: torch.Tensor, polarizability: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(Δu (N, 3), per-atom U_iu (N,))`` for an ``(N,)`` or ``(N, 3, 3)`` polarizability."""
    if polarizability.ndim == 1:
        induced = polarizability.unsqueeze(-1) * field
    else:
        induced = torch.einsum("nab,nb->na", polarizability, field)
    return induced, -0.5 * (field * induced).sum(-1)


def dielectric_scaling(
    polarizability: torch.Tensor,
    batch: torch.Tensor,
    volume: torch.Tensor,
    eps_inf: float,
    periodic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""``(χ, ε_e)`` per graph, the paper's Eqs. 24-25.

    .. math::
        \chi = \frac{1}{\varepsilon_0 V}\sum_i \frac{\operatorname{tr}\alpha_i}{3},
        \qquad \varepsilon_0 = \frac{1}{4\pi k_e}, \qquad
        \varepsilon_e = \frac{\varepsilon_\infty}{1 + \chi}

    with ``α_i`` the latent polarizabilities (e·A²/V; ``(N,)`` or
    ``(N, 3, 3)``) and ``V`` the cell volume (A³), which for a slab includes
    the vacuum. Graphs that are not ``periodic`` (no cell) get χ = 0 and
    ε_e = 1 (paper, p. 3). Physical quantities follow as
    ``α_phys = ε_e Σ α_i``, ``Z*_phys = √ε_e Z``, ``P_phys = √ε_e P``.
    """
    from mace_er.units import COULOMB_CONSTANT_EV_A

    if polarizability.ndim == 1:
        trace = polarizability
    else:
        trace = polarizability.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0
    num_graphs = volume.shape[0]
    total = torch.zeros(num_graphs, dtype=trace.dtype, device=trace.device).index_add(
        0, batch.to(torch.long), trace
    )
    chi = 4.0 * torch.pi * COULOMB_CONSTANT_EV_A * total / volume.to(trace.dtype)
    chi = torch.where(periodic, chi, torch.zeros_like(chi))
    eps_e = torch.where(periodic, eps_inf / (1.0 + chi), torch.ones_like(chi))
    return chi, eps_e


def frame_polarizability(
    atomic_polarizability: Any, cell: Any, pbc: Any, eps_inf: float
) -> tuple[float, float, torch.Tensor]:
    """``(χ, ε_e, α_sys)`` of one frame: α_sys = ε_e k_e Σ α_i, (3, 3) in A³ (Eq. 30).

    ``atomic_polarizability`` is the model's latent ``(N,)`` or ``(N, 3, 3)``
    (e·A²/V), ``cell`` the frame's (3, 3) cell (its volume, vacuum included),
    ``pbc`` its periodicity: a frame with no periodic axis has ε_e = 1.
    """
    from mace_er.units import COULOMB_CONSTANT_EV_A

    alpha = torch.as_tensor(atomic_polarizability, dtype=torch.float64)
    periodic = bool(torch.as_tensor(pbc).any())
    volume = abs(float(torch.linalg.det(torch.as_tensor(cell, dtype=torch.float64))))
    chi, eps_e = dielectric_scaling(
        alpha,
        torch.zeros(alpha.shape[0], dtype=torch.long),
        torch.tensor([volume if periodic else 1.0], dtype=torch.float64),
        eps_inf,
        torch.tensor([periodic]),
    )
    total = alpha.sum(0)
    if total.ndim == 0:
        total = total * torch.eye(3, dtype=torch.float64)
    return (
        float(chi[0]),
        float(eps_e[0]),
        float(eps_e[0]) * COULOMB_CONSTANT_EV_A * total,
    )

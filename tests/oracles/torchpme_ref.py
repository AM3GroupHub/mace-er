"""Full Coulomb energy from torch-pme, an independent external implementation.

``E_full = E_real(erfc) + E_recip − E_self − E_background`` with torch-pme's
own Ewald code; subtracting :func:`mace_lr.lr.reference.realspace_erfc_energy`
leaves exactly what our term computes. The smearing convention:
torch-pme's Gaussian width ``σ`` relates to our ``α`` by ``σ = 1/(√2 α)``
(``exp(−σ²k²/2) = exp(−k²/4α²)``, ``erfc(r/(√2σ)) = erfc(αr)``).

Requires ``torch-pme`` and ``ase`` (neighbour list); both are test-only deps.
"""

from __future__ import annotations

import math

import torch


def torchpme_full_coulomb(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    r_cutoff: float,
    accuracy: float = 1e-12,
    prefactor: float = 1.0,
) -> torch.Tensor:
    """Total Coulomb energy of one periodic cell via ``torchpme.EwaldCalculator``.

    Returned in ``prefactor`` × e^2/A units; differentiable in ``positions``
    and ``charges`` (the neighbour list is built from detached positions and
    the distances are recomputed differentiably from the shifts).
    """
    import torchpme  # noqa: PLC0415  (test-only dependency)
    from ase import Atoms  # noqa: PLC0415
    from ase.neighborlist import neighbor_list  # noqa: PLC0415

    smearing = 1.0 / (math.sqrt(2.0) * alpha)
    k_cutoff = 2.0 * alpha * math.sqrt(-math.log(accuracy))
    # torch-pme derives ns = ceil(|a_i| * (2 pi / lr_wavelength) / 2 pi) and then
    # takes the FFT frequencies of an ns-point grid, which span only +-ns/2: the
    # effective |k| cutoff is HALF of 2 pi / lr_wavelength (verified: at
    # lr_wavelength = 2 pi / k_cutoff the k-sum is still 3e-4 eV short on a
    # 16-charge cell; at pi / k_cutoff it agrees with the explicit sum to 1e-14).
    lr_wavelength = math.pi / k_cutoff

    atoms = Atoms(
        positions=positions.detach().cpu().numpy(),
        cell=cell.detach().cpu().numpy(),
        pbc=True,
    )
    i, j, shifts = neighbor_list("ijS", atoms, r_cutoff)  # full list, both directions
    i = torch.as_tensor(i, dtype=torch.long, device=positions.device)
    j = torch.as_tensor(j, dtype=torch.long, device=positions.device)
    shifts = torch.as_tensor(shifts, dtype=cell.dtype, device=positions.device)
    vectors = positions[j] - positions[i] + shifts @ cell
    distances = vectors.norm(dim=1)
    neighbor_indices = torch.stack([i, j], dim=1)

    potential = torchpme.CoulombPotential(smearing=smearing, prefactor=prefactor)
    calculator = torchpme.EwaldCalculator(
        potential=potential, lr_wavelength=lr_wavelength, full_neighbor_list=True
    ).to(device=positions.device, dtype=positions.dtype)
    potentials = calculator.forward(
        charges.unsqueeze(1), cell, positions, neighbor_indices, distances
    )
    return (charges.unsqueeze(1) * potentials).sum()

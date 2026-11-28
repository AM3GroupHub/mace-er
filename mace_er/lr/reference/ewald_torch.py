r"""Differentiable pure-torch pieces of the Ewald split, in e^2/A (k_e = 1).

* :func:`reciprocal_energy_per_atom` -- explicit k-sum, ``recip - self -
  background`` distributed per atom exactly as nvalchemiops distributes it:

  .. math::
      e_i = \frac{2\pi}{V} q_i \sum_{k\neq 0} \frac{e^{-k^2/4\alpha^2}}{k^2}
            \,\mathrm{Re}\!\left[e^{-ik\cdot r_i} S(k)\right]
            - \frac{\alpha}{\sqrt\pi} q_i^2 - \frac{\pi q_i Q}{2\alpha^2 V}

  Summing over atoms gives the textbook formula. Fully differentiable in
  positions, charges and cell (the reciprocal vectors are built from the cell
  inside, so a strained cell gives a physical virial). Slow: O(N K) with a
  dense (N, K) phase matrix; an oracle and a CPU fallback, not a backend.
* :func:`slab_correction_per_atom` -- Yeh-Berkowitz with the Ballenegger et
  al. (2009) Eq. 29 extension for Q != 0, distributed per atom.
* :func:`isolated_erf_energy_per_atom` -- ``½ q_i Σ_{j≠i} q_j erf(αr_ij)/r_ij``
  over graphs in a batch, the infinite-volume limit of the same split.
"""

from __future__ import annotations

import math

import torch


def k_cutoff_from_accuracy(alpha: float, accuracy: float) -> float:
    """``2 alpha sqrt(-ln accuracy)``: exp(-k^2/4 alpha^2) has fallen to ``accuracy``."""
    if not 0.0 < accuracy < 1.0:
        raise ValueError(f"accuracy must be in (0, 1), got {accuracy}")
    return 2.0 * alpha * math.sqrt(-math.log(accuracy))


def _k_vectors(
    cell: torch.Tensor, k_cutoff: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """All k != 0 with |k| <= k_cutoff for one cell (rows = lattice vectors)."""
    reciprocal = (
        2.0 * math.pi * torch.linalg.inv(cell).T
    )  # rows b_i, a_i . b_j = 2 pi d_ij
    # |n_i| = |k . a_i| / 2pi <= k_cutoff |a_i| / 2pi for any cell shape
    lengths = cell.detach().norm(dim=1)
    n_max = torch.ceil(k_cutoff * lengths / (2.0 * math.pi)).long().tolist()
    ranges = [torch.arange(-n, n + 1, device=cell.device) for n in n_max]
    miller = torch.cartesian_prod(*ranges).to(cell.dtype)
    miller = miller[(miller != 0).any(dim=1)]
    k = miller @ reciprocal
    k2 = (k * k).sum(dim=1)
    keep = k2.detach() <= k_cutoff**2
    return k[keep], k2[keep]


def reciprocal_energy_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    background: bool = True,
) -> torch.Tensor:
    """Per-atom ``recip - self - background`` (N,) in e^2/A for one graph."""
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must be (N, 3), got {tuple(positions.shape)}")
    if charges.shape != (positions.shape[0],):
        raise ValueError(f"charges must be (N,), got {tuple(charges.shape)}")
    if cell.shape != (3, 3):
        raise ValueError(f"cell must be (3, 3), got {tuple(cell.shape)}")
    volume = torch.linalg.det(cell).abs()
    k, k2 = _k_vectors(cell, k_cutoff)
    weights = torch.exp(-k2 / (4.0 * alpha**2)) / k2  # (K,)
    phase = positions @ k.T  # (N, K)
    cos, sin = torch.cos(phase), torch.sin(phase)
    real = (charges[:, None] * cos).sum(dim=0)  # Re S(k)
    imag = (charges[:, None] * sin).sum(dim=0)  # Im S(k)
    per_atom_recip = (
        (2.0 * math.pi / volume)
        * charges
        * ((weights * (cos * real + sin * imag)).sum(dim=1))
    )
    self_term = (alpha / math.sqrt(math.pi)) * charges**2
    energy = per_atom_recip - self_term
    if background:
        energy = energy - math.pi * charges * charges.sum() / (2.0 * alpha**2 * volume)
    return energy


def batched_reciprocal_energy_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    batch: torch.Tensor,
    alpha: float,
    k_cutoff: float,
    num_graphs: int | None = None,
    background: bool = True,
) -> torch.Tensor:
    """Per-atom energies (N,) for a batch of graphs with cells (B, 3, 3)."""
    cell = cell.reshape(-1, 3, 3)
    num_graphs = cell.shape[0] if num_graphs is None else num_graphs
    out = torch.zeros(
        positions.shape[0], dtype=positions.dtype, device=positions.device
    )
    for g in range(num_graphs):
        idx = (batch == g).nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        e = reciprocal_energy_per_atom(
            positions[idx],
            charges[idx],
            cell[g],
            alpha,
            k_cutoff,
            background=background,
        )
        out = out.index_add(0, idx, e)
    return out


def open_axis_normal(cell: torch.Tensor, open_axis: int) -> torch.Tensor:
    """Unit normal to the two periodic lattice vectors, oriented like the open row.

    ``cell`` (3, 3) rows are lattice vectors; ``open_axis`` is the row index of
    the non-periodic direction. Right-handed for a right-handed cell; if the
    open row is (numerically) zero the cross-product orientation is kept.
    """
    p1, p2 = (open_axis + 1) % 3, (open_axis + 2) % 3
    normal = torch.linalg.cross(cell[p1], cell[p2])
    normal = normal / normal.norm()
    old = cell[open_axis]
    sign = torch.where(
        (old.detach() * normal.detach()).sum() < 0,
        torch.tensor(-1.0, dtype=cell.dtype, device=cell.device),
        torch.tensor(1.0, dtype=cell.dtype, device=cell.device),
    )
    return normal * sign


def slab_correction_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    cell: torch.Tensor,
    open_axis: int,
) -> torch.Tensor:
    r"""Yeh-Berkowitz slab correction per atom, e^2/A, one graph.

    .. math::
        E_{YB} = \frac{2\pi}{V}\left[M_n^2 - Q\sum_i q_i z_i^2 - \frac{Q^2 L_n^2}{12}\right],
        \quad M_n = \sum_i q_i z_i,\; z_i = r_i\cdot\hat n

    (Ballenegger, Arnold, Cerdà, J. Chem. Phys. 131, 094107 (2009), Eq. 29;
    reduces to :math:`2\pi M_n^2/V` for a neutral slab). Uses the raw,
    unwrapped normal coordinate, exactly like nvalchemiops -- the slab must be
    contiguous along the open axis. Per-atom split
    ``(2π/V)[q_i z_i M_n − Q q_i z_i² − q_i Q L_n²/12]`` sums to the total.
    """
    normal = open_axis_normal(cell, open_axis)
    z = positions @ normal
    length = (cell[open_axis] * normal).sum()
    volume = torch.linalg.det(cell).abs()
    total_charge = charges.sum()
    dipole = (charges * z).sum()
    per_atom = (
        charges * z * dipole
        - total_charge * charges * z**2
        - charges * total_charge * length**2 / 12.0
    )
    return (2.0 * math.pi / volume) * per_atom


def isolated_erf_energy_per_atom(
    positions: torch.Tensor,
    charges: torch.Tensor,
    alpha: float,
    batch: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""``e_i = ½ q_i Σ_{j≠i, same graph} q_j erf(α r_ij)/r_ij`` in e^2/A.

    Dense O(N^2). No self term (``j != i``), no background (no images), no
    cutoff. Near coincidence the analytic branch is replaced by the series
    ``(2α/√π)(1 − x²/3 + x⁴/10 − x⁶/42)``, ``x = αr``, for ``x² < 1e-4``,
    which keeps first and second derivatives finite at r → 0.
    """
    n = positions.shape[0]
    if n == 0:
        return torch.zeros(0, dtype=positions.dtype, device=positions.device)
    delta = positions.unsqueeze(1) - positions.unsqueeze(0)  # (N, N, 3)
    r2 = (delta * delta).sum(-1)
    active = ~torch.eye(n, dtype=torch.bool, device=positions.device)
    if batch is not None:
        active = active & (batch.unsqueeze(1) == batch.unsqueeze(0))
    x2 = alpha**2 * torch.where(active, r2, torch.zeros_like(r2))
    small = x2 < 1e-4
    safe_r = torch.sqrt(torch.where(small, torch.ones_like(r2), r2))
    series = (2.0 * alpha / math.sqrt(math.pi)) * (
        1.0 - x2 / 3.0 + x2**2 / 10.0 - x2**3 / 42.0
    )
    kernel = torch.where(small, series, torch.erf(alpha * safe_r) / safe_r)
    kernel = torch.where(active, kernel, torch.zeros_like(kernel))
    return 0.5 * charges * (kernel @ charges)

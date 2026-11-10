"""Independent references for the charge-plus-dipole sums (docs/multipoles.md).

* :func:`random_multipoles` -- seeded charges and dipoles in a cell.
* :func:`dipoles_as_charge_pairs` -- each dipole ``u`` as charges ``±|u|/d``
  at ``±d û/2``: as ``d → 0`` every sum over these sites converges to the
  multipole sum, so the validated charge-only code becomes an oracle.
* :func:`realspace_erfc_multipole_energy` -- the screened ``erfc(αr)/r``
  multipole lattice sum; with the reciprocal sum it must not depend on α.
* :func:`pair_loop_isolated` -- Appendix B's pair formula, one pair at a time,
  in plain Python floats.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch

DT = torch.float64

TRICLINIC = ((10.0, 0.0, 0.0), (1.5, 9.0, 0.0), (0.8, -1.2, 11.0))


def random_multipoles(
    n=6, cell=TRICLINIC, seed=0, charge=0.0, dipole_scale=0.3, device="cpu"
):
    """``(pos (n, 3), q (n,), u (n, 3), cell (3, 3))``: uniform fractional
    positions, normal charges summing to ``charge``, normal dipoles."""
    rng = np.random.default_rng(seed)
    cell = torch.tensor(cell, dtype=DT, device=device)
    frac = torch.tensor(rng.uniform(0.0, 1.0, size=(n, 3)), dtype=DT, device=device)
    q = rng.normal(size=n)
    q = q - q.mean() + charge / n
    u = dipole_scale * rng.normal(size=(n, 3))
    return (
        frac @ cell,
        torch.tensor(q, dtype=DT, device=device),
        torch.tensor(u, dtype=DT, device=device),
        cell,
    )


def dipoles_as_charge_pairs(pos, q, u, d):
    """Sites ``(positions (3N, 3), charges (3N,))``: the atoms with ``q``, then
    ``+|u|/d`` at ``r + d û/2`` and ``−|u|/d`` at ``r − d û/2`` per atom."""
    norm = u.norm(dim=1, keepdim=True)
    unit = u / norm
    plus = pos + 0.5 * d * unit
    minus = pos - 0.5 * d * unit
    magnitude = norm.squeeze(1) / d
    return torch.cat([pos, plus, minus]), torch.cat([q, magnitude, -magnitude])


def realspace_erfc_multipole_energy(pos, q, u, cell, alpha, r_cutoff):
    """``½ Σ_{i,j} Σ_n' E_ij(r_j − r_i + n)`` with the erfc kernels, float.

    ``C0 = erfc(αr)/r``, ``C1 = [C0 + (2α/√π)e^{−α²r²}]/r²``,
    ``C2 = [3 C1 + (4α³/√π) e^{−α²r²}]/r²`` in the pair energy
    ``q_i q_j C0 + C1 (q_j u_i − q_i u_j)·r + C1 u_i·u_j − C2 (u_i·r)(u_j·r)``.
    The prime drops ``i = j`` at ``n = 0``.
    """
    pos = pos.detach().cpu().numpy()
    q = q.detach().cpu().numpy()
    u = u.detach().cpu().numpy()
    cell = cell.detach().cpu().numpy()
    reciprocal = np.linalg.inv(cell).T
    n_max = [math.ceil(r_cutoff * np.linalg.norm(b)) for b in reciprocal]
    two_a = 2.0 * alpha / math.sqrt(math.pi)
    four_a3 = 4.0 * alpha**3 / math.sqrt(math.pi)
    total = 0.0
    n = len(q)
    for shift in itertools.product(*[range(-m, m + 1) for m in n_max]):
        t = np.array(shift, dtype=float) @ cell
        for i in range(n):
            for j in range(n):
                if shift == (0, 0, 0) and i == j:
                    continue
                r = pos[j] - pos[i] + t
                dist = float(np.linalg.norm(r))
                if dist > r_cutoff:
                    continue
                g = math.exp(-((alpha * dist) ** 2))
                c0 = math.erfc(alpha * dist) / dist
                c1 = (c0 + two_a * g) / dist**2
                c2 = (3.0 * c1 + four_a3 * g) / dist**2
                total += 0.5 * (
                    q[i] * q[j] * c0
                    + c1 * float((q[j] * u[i] - q[i] * u[j]) @ r)
                    + c1 * float(u[i] @ u[j])
                    - c2 * float(u[i] @ r) * float(u[j] @ r)
                )
    return total


def pair_loop_isolated(pos, q, u, alpha, batch=None):
    """``(energy per atom, potential, field)`` as Python lists, Appendix B pair by pair."""
    pos = pos.detach().cpu().numpy()
    q = q.detach().cpu().numpy()
    u = u.detach().cpu().numpy()
    n = len(q)
    batch = [0] * n if batch is None else batch.tolist()
    two_a = 2.0 * alpha / math.sqrt(math.pi)
    four_a3 = 4.0 * alpha**3 / math.sqrt(math.pi)
    energy = [0.0] * n
    potential = [0.0] * n
    field = [np.zeros(3) for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i == j or batch[i] != batch[j]:
                continue
            r = pos[j] - pos[i]
            dist = float(np.linalg.norm(r))
            g = math.exp(-((alpha * dist) ** 2))
            b0 = math.erf(alpha * dist) / dist
            b1 = (b0 - two_a * g) / dist**2
            b2 = (3.0 * b1 - four_a3 * g) / dist**2
            pair = (
                q[i] * q[j] * b0
                + b1 * float((q[j] * u[i] - q[i] * u[j]) @ r)
                + b1 * float(u[i] @ u[j])
                - b2 * float(u[i] @ r) * float(u[j] @ r)
            )
            energy[i] += 0.5 * pair
            potential[i] += q[j] * b0 - b1 * float(u[j] @ r)
            field[i] = field[i] + (
                -q[j] * b1 * r + b2 * float(u[j] @ r) * r - b1 * u[j]
            )
    return energy, potential, [f.tolist() for f in field]

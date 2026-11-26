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


# ---------------------------------------------------------------- quadrupoles
# Independent references for the quadrupole terms. The kernel
# derivatives come from autograd of erf(αr)/r and erfc(αr)/r, so the pair
# algebra of mace_lr.lr.reference.multipole_torch is checked against the
# multipole operators applied term by term, not against itself.


def random_quadrupoles(n=6, seed=0, scale=0.25, device="cpu"):
    """``(n, 3, 3)`` seeded symmetric traceless tensors, entries of rms ~ ``scale``."""
    rng = np.random.default_rng(1000 + seed)
    a = rng.normal(size=(n, 3, 3))
    a = 0.5 * (a + a.transpose(0, 2, 1))
    a = a - np.trace(a, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3.0
    return torch.tensor(scale * a, dtype=DT, device=device)


def quadrupoles_as_point_charges(pos, quadrupoles, d):
    """Sites ``(6N, 3)`` and charges ``(6N,)``: each traceless ``Q = Σ_k λ_k e_k e_kᵀ``
    as charges ``λ_k / (2 d²)`` at ``r ± d e_k``. Their total charge and dipole
    vanish, their second moment ``∫ (r r − r²/3) ρ`` is exactly ``Q`` (the
    trace part ``Σ λ_k = 0``), and the next moment they carry is O(d²)."""
    lam, vec = torch.linalg.eigh(quadrupoles)  # (N, 3), (N, 3, 3) columns e_k
    sites, charges = [], []
    for k in range(3):
        e = vec[:, :, k]
        c = lam[:, k] / (2.0 * d * d)
        sites += [pos + d * e, pos - d * e]
        charges += [c, c]
    return torch.cat(sites), torch.cat(charges)


def _kernel_derivatives(kernel, vectors, order=4):
    """``[T0 (P,), T1 (P, 3), …, T_order (P, 3, …, 3)]``: Cartesian derivatives of
    ``kernel(|r|)`` at each row of ``vectors``, by nested autograd."""
    from torch.func import jacfwd, jacrev, vmap

    def scalar(v):
        return kernel(torch.sqrt((v * v).sum()))

    funcs = [scalar, jacrev(scalar)]
    for _ in range(order - 1):
        funcs.append(jacfwd(funcs[-1]))
    return [vmap(f)(vectors) for f in funcs[: order + 1]]


def _pair_operator_energy(t, qi, ui, Qi, qj, uj, Qj):
    """``D_i D_j φ`` per pair, ``D_i = q_i − u_i·∂ + ½ Q_i:∂∂`` (source at r_i),
    ``D_j = q_j + u_j·∂ + ½ Q_j:∂∂``, with ``∂`` along ``r = r_j − r_i``."""
    t0, t1, t2, t3, t4 = t
    e = qi * qj * t0
    e = e + ((qi[:, None] * uj - qj[:, None] * ui) * t1).sum(-1)
    e = e - torch.einsum("pa,pab,pb->p", ui, t2, uj)
    e = e + 0.5 * ((qi[:, None, None] * Qj + qj[:, None, None] * Qi) * t2).sum((-1, -2))
    e = e + 0.5 * torch.einsum("pab,pc,pabc->p", Qi, uj, t3)
    e = e - 0.5 * torch.einsum("pa,pbc,pabc->p", ui, Qj, t3)
    e = e + 0.25 * torch.einsum("pab,pabcd,pcd->p", Qi, t4, Qj)
    return e


def realspace_erfc_quadrupole_energy(pos, q, u, quadrupoles, cell, alpha, r_cutoff):
    """``½ Σ_{i,j} Σ_n' D_i D_j erfc(α|r|)/|r|`` at ``r = r_j − r_i + n``, the
    screened real-space lattice sum of charges, dipoles and quadrupoles, float.
    The prime drops ``i = j`` at ``n = 0``. Kernel derivatives by autograd."""
    with torch.no_grad():
        reciprocal = torch.linalg.inv(cell).T
        n_max = [math.ceil(r_cutoff * float(b.norm())) for b in reciprocal]
    shifts = (
        torch.tensor(
            list(itertools.product(*[range(-m, m + 1) for m in n_max])), dtype=DT
        )
        @ cell
    )
    n = len(q)
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    r = pos[jj][None, :, :] - pos[ii][None, :, :] + shifts[:, None, :]  # (S, n², 3)
    r = r.reshape(-1, 3)
    i_idx = ii.repeat(shifts.shape[0])
    j_idx = jj.repeat(shifts.shape[0])
    dist = r.norm(dim=-1)
    keep = (dist < r_cutoff) & (dist > 1e-12)
    r, i_idx, j_idx = r[keep], i_idx[keep], j_idx[keep]
    t = _kernel_derivatives(lambda x: torch.erfc(alpha * x) / x, r)
    e = _pair_operator_energy(
        t,
        q[i_idx],
        u[i_idx],
        quadrupoles[i_idx],
        q[j_idx],
        u[j_idx],
        quadrupoles[j_idx],
    )
    return float(0.5 * e.sum())


def pair_loop_isolated_quadrupoles(pos, q, u, quadrupoles, alpha, batch=None):
    """``(energy per atom, Φ, E, ∇E)`` of the isolated erf sum by the multipole
    operators with autograd kernel derivatives: ``Φ_i = Σ_j [q_j T0 − u_j·T1 +
    ½ Q_j:T2]``, ``E_i = −Σ_j [q_j T1 − u_j·T2 + ½ Q_j:T3]``, ``∇E_i = −Σ_j
    [q_j T2 − u_j·T3 + ½ Q_j:T4]`` at ``s = r_i − r_j``, and the energy from the
    symmetric pair operator. ``∇E`` is returned in full (not detraced)."""
    n = len(q)
    batch = torch.zeros(n, dtype=torch.long) if batch is None else batch
    ii, jj = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    ii, jj = ii.reshape(-1), jj.reshape(-1)
    keep = (ii != jj) & (batch[ii] == batch[jj])
    ii, jj = ii[keep], jj[keep]
    kernel = lambda x: torch.erf(alpha * x) / x  # noqa: E731
    s = pos[ii] - pos[jj]
    t0, t1, t2, t3, t4 = _kernel_derivatives(kernel, s)
    qj, uj, Qj = q[jj], u[jj], quadrupoles[jj]
    phi = qj * t0 - (uj * t1).sum(-1) + 0.5 * (Qj * t2).sum((-1, -2))
    field = -(
        qj[:, None] * t1
        - torch.einsum("pa,pab->pb", uj, t2)
        + 0.5 * torch.einsum("pab,pabc->pc", Qj, t3)
    )
    grad = -(
        qj[:, None, None] * t2
        - torch.einsum("pa,pabc->pbc", uj, t3)
        + 0.5 * torch.einsum("pab,pabcd->pcd", Qj, t4)
    )
    zeros = torch.zeros(n, dtype=DT)
    potential = zeros.index_add(0, ii, phi)
    e_field = torch.zeros(n, 3, dtype=DT).index_add(0, ii, field)
    gradient = torch.zeros(n, 3, 3, dtype=DT).index_add(0, ii, grad)
    r = pos[jj] - pos[ii]
    pair = _pair_operator_energy(
        _kernel_derivatives(kernel, r),
        q[ii],
        u[ii],
        quadrupoles[ii],
        q[jj],
        u[jj],
        quadrupoles[jj],
    )
    energy = zeros.index_add(0, ii, 0.5 * pair)
    return energy, potential, e_field, gradient

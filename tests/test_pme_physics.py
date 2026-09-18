"""Validation of the nvalchemiops electrostatics engine itself (not our wrapper).

Pins the things the whole design rests on: the PME energy is right in absolute
terms, it is twice differentiable, the spline-order hazard is what we think it
is, and the known 0.4.1 quirks (energy/gradient culling, zero cell -> NaN,
int64 batch_idx) are pinned so that an upstream change is noticed.
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from nvalchemiops.torch.interactions.electrostatics.ewald import ewald_reciprocal_space
from nvalchemiops.torch.interactions.electrostatics.k_vectors import (
    generate_k_vectors_ewald_summation,
)
from nvalchemiops.torch.interactions.electrostatics.pme import (
    particle_mesh_ewald,
    pme_reciprocal_space,
)
from nvalchemiops.torch.neighbors import neighbor_list

from mace_lr.units import COULOMB_CONSTANT_EV_A as KE

MADELUNG_NACL = 1.7475645946331821
SPLINE_ORDER = 6
DT = torch.float64


def nacl(reps, a=1.0, device="cpu"):
    pos, q = [], []
    for s in itertools.product(range(reps), repeat=3):
        for i, j, k in itertools.product(range(2), repeat=3):
            pos.append([(s[0] + i / 2) * a, (s[1] + j / 2) * a, (s[2] + k / 2) * a])
            q.append(1.0 if (i + j + k) % 2 == 0 else -1.0)
    return (
        torch.tensor(pos, dtype=DT, device=device),
        torch.tensor(q, dtype=DT, device=device),
        torch.eye(3, dtype=DT, device=device) * (a * reps),
    )


def test_full_engine_reproduces_the_madelung_constant(device):
    """Absolute PME energy is right (real + reciprocal + corrections), not merely self-consistent."""
    pos, q, cell = nacl(reps=3, device=device)
    pbc = torch.tensor([True] * 3, device=device)
    nl, ptr, shifts = neighbor_list(
        pos,
        0.49 * 3.0,
        cell=cell,
        pbc=pbc,
        return_neighbor_list=True,
        max_neighbors=4096,
    )
    energy = particle_mesh_ewald(
        pos,
        q,
        cell,
        neighbor_list=nl,
        neighbor_ptr=ptr,
        neighbor_shifts=shifts,
        energy_reduction="system",
        alpha=2.5,
        mesh_dimensions=(96, 96, 96),
        spline_order=SPLINE_ORDER,
    )
    madelung = -float(energy) * 2.0 / pos.shape[0] * 0.5
    assert abs(madelung - MADELUNG_NACL) / MADELUNG_NACL < 1e-5


@pytest.mark.parametrize("order", [3, 4, 5, 6])
def test_reciprocal_sum_is_present_for_supported_spline_orders(device, order):
    """Guard the silent-failure mode: recip must not collapse to -self_energy."""
    pos, q, cell = nacl(reps=2, device=device)
    alpha = 2.0
    self_energy = alpha / math.sqrt(math.pi) * float((q * q).sum())
    got = float(
        pme_reciprocal_space(
            pos,
            q,
            cell,
            alpha=alpha,
            mesh_dimensions=(64, 64, 64),
            spline_order=order,
            energy_reduction="system",
        )
    )
    assert abs(got + self_energy) > 1e-3


def test_unsupported_spline_order_silently_drops_the_reciprocal_sum(device):
    """Pins the hazard our MAX_SPLINE_ORDER = 6 guards against (fails if upstream fixes it)."""
    pos, q, cell = nacl(reps=2, device=device)
    alpha = 2.0
    self_energy = alpha / math.sqrt(math.pi) * float((q * q).sum())
    try:
        got = float(
            pme_reciprocal_space(
                pos,
                q,
                cell,
                alpha=alpha,
                mesh_dimensions=(64, 64, 64),
                spline_order=7,
                energy_reduction="system",
            )
        )
    except Exception:  # noqa: BLE001 -- raising would be an acceptable upstream fix
        pytest.skip(
            "nvalchemiops now refuses spline_order 7; relax MAX_SPLINE_ORDER deliberately"
        )
    assert abs(got + self_energy) <= 1e-10 * self_energy, (
        "order 7 no longer returns -E_self; revisit MAX_SPLINE_ORDER"
    )


def test_energy_is_twice_differentiable(device):
    """Force training backprops through an autograd force: needs double backward."""
    gen = torch.Generator("cpu").manual_seed(0)
    box, n = 8.0, 12
    pos = (torch.rand((n, 3), generator=gen, dtype=DT) * box * 0.8 + box * 0.1).to(
        device
    )
    q = torch.randn(n, generator=gen, dtype=DT).to(device)
    q[-1] = -q[:-1].sum()
    cell = torch.eye(3, dtype=DT, device=device) * box

    def energy(p, c):
        return pme_reciprocal_space(
            p,
            c,
            cell,
            alpha=1.0,
            mesh_dimensions=(32, 32, 32),
            spline_order=SPLINE_ORDER,
            energy_reduction="system",
        )

    p = pos.clone().requires_grad_(True)
    c = q.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: energy(x, q), (p,), eps=1e-6, atol=1e-6, nondet_tol=1e-8
    )
    assert torch.autograd.gradcheck(
        lambda x: energy(pos, x), (c,), eps=1e-6, atol=1e-6, nondet_tol=1e-8
    )
    p = pos.clone().requires_grad_(True)
    c = q.clone().requires_grad_(True)
    force = -torch.autograd.grad(energy(p, c), p, create_graph=True)[0]
    grad_q = torch.autograd.grad((force**2).sum(), c)[0]
    assert torch.isfinite(grad_q).all() and float(grad_q.norm()) > 0.0


def _fd_force_residual(energy_fn, pos, h=1e-4):
    """max |F_analytic - F_FD| over all atoms and components."""
    p = pos.clone().requires_grad_(True)
    analytic = -torch.autograd.grad(energy_fn(p), p)[0]
    numeric = torch.zeros_like(pos)
    for i in range(pos.shape[0]):
        for k in range(3):
            plus, minus = pos.clone(), pos.clone()
            plus[i, k] += h
            minus[i, k] -= h
            numeric[i, k] = -(energy_fn(plus) - energy_fn(minus)) / (2 * h)
    return float((analytic - numeric).abs().max())


def test_pme_energy_gradient_consistency_pinned(device):
    """T1.18: nvalchemiops 0.4.1 culls B-spline weights <= 1e-8 in the energy kernels
    but not in the gradient path (nvalchemiops/math/spline.py:1293-1461), so PME
    forces are not exactly the gradient of the returned PME energy. The residual is
    harmless for training but bounded here as a *negative expectation*: if it drops
    below 1e-6 eV/A upstream fixed it and the PME gates can be tightened. Explicit
    Ewald is exactly consistent. Upstream issue: to be filed (upstream/README.md)."""
    gen = torch.Generator("cpu").manual_seed(0)
    n, box, alpha = 64, 12.0, 0.5
    pos = (torch.rand((n, 3), generator=gen, dtype=DT) * box).to(device)
    q = torch.randn(n, generator=gen, dtype=DT).to(device)
    q = q - q.mean()
    cell = torch.eye(3, dtype=DT, device=device) * box
    batch_idx = torch.zeros(n, dtype=torch.int32, device=device)

    def pme(p):
        return (
            KE
            * pme_reciprocal_space(
                p,
                q,
                cell.view(1, 3, 3),
                alpha=alpha,
                mesh_dimensions=(24, 24, 24),
                spline_order=6,
                batch_idx=batch_idx,
                energy_reduction="system",
            ).sum()
        )

    k_cutoff = 2 * alpha * math.sqrt(-math.log(1e-10))
    alpha_t = torch.full((1,), alpha, dtype=DT, device=device)

    def ewald(p):
        kv = generate_k_vectors_ewald_summation(cell.view(1, 3, 3), k_cutoff)
        return (
            KE
            * ewald_reciprocal_space(
                p,
                q,
                cell.view(1, 3, 3),
                kv,
                alpha_t,
                batch_idx=batch_idx,
                energy_reduction="system",
            ).sum()
        )

    pme_residual = _fd_force_residual(pme, pos)
    ewald_residual = _fd_force_residual(ewald, pos)
    assert ewald_residual <= 1e-8, ewald_residual
    assert 1e-6 <= pme_residual <= 1e-3, pme_residual


def test_zero_cell_gives_nan_silently(device):
    """Pins the trap our term guards against with its volume check."""
    pos = torch.rand((4, 3), dtype=DT, device=device) * 5
    q = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=DT, device=device)
    try:
        energy = pme_reciprocal_space(
            pos,
            q,
            torch.zeros((1, 3, 3), dtype=DT, device=device),
            alpha=0.5,
            mesh_dimensions=(8, 8, 8),
            spline_order=6,
            batch_idx=torch.zeros(4, dtype=torch.int32, device=device),
            energy_reduction="system",
        )
    except Exception:  # noqa: BLE001
        pytest.skip("nvalchemiops now refuses a zero cell")
    assert torch.isnan(energy).any() or torch.isinf(energy).any()


def test_int64_batch_idx_is_refused_by_pme(device):
    pos = torch.rand((4, 3), dtype=DT, device=device) * 5
    q = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=DT, device=device)
    cell = torch.eye(3, dtype=DT, device=device).view(1, 3, 3) * 5
    with pytest.raises(RuntimeError):
        pme_reciprocal_space(
            pos,
            q,
            cell,
            alpha=0.5,
            mesh_dimensions=(8, 8, 8),
            spline_order=6,
            batch_idx=torch.zeros(4, dtype=torch.int64, device=device),
            energy_reduction="system",
        )

"""Induced charges and dipoles (docs/multipoles.md): the response functions alone,
and their energies through the pure-torch sums, including the force-loss and
stress-loss derivatives training needs."""

from __future__ import annotations

import pytest
import torch

from mace_lr.lr.induced import induced_charges, induced_dipoles
from mace_lr.lr.reference.multipole_torch import multipole_reciprocal
from tests.oracles.multipoles import DT, random_multipoles

BATCH = torch.tensor([0, 0, 0, 1, 1, 1, 1])


def potentials(seed=0):
    g = torch.Generator().manual_seed(seed)
    phi = torch.randn(7, generator=g, dtype=DT)
    kappa = torch.rand(7, generator=g, dtype=DT)
    return phi, kappa


class TestInducedCharges:
    def test_each_graph_stays_neutral(self):
        phi, kappa = potentials()
        dq, _ = induced_charges(phi, kappa, BATCH, 2)
        sums = torch.zeros(2, dtype=DT).index_add(0, BATCH, dq)
        assert sums.abs().max() < 1e-15
        cheng, _ = induced_charges(phi, kappa, BATCH, 2, neutral=False)
        assert torch.zeros(2, dtype=DT).index_add(0, BATCH, cheng).abs().min() > 1e-3

    def test_a_constant_per_graph_shift_of_the_potential_changes_nothing(self):
        phi, kappa = potentials()
        shift = torch.tensor([0.7, -2.3], dtype=DT)[BATCH]
        dq, energy = induced_charges(phi, kappa, BATCH, 2)
        dq2, energy2 = induced_charges(phi + shift, kappa, BATCH, 2)
        assert torch.allclose(dq, dq2, rtol=0, atol=1e-14)
        assert torch.allclose(energy, energy2, rtol=0, atol=1e-14)

    def test_equals_chengs_form_when_the_weighted_potential_vanishes(self):
        phi, kappa = potentials()
        weight = torch.zeros(2, dtype=DT).index_add(0, BATCH, kappa)
        mean = torch.zeros(2, dtype=DT).index_add(0, BATCH, kappa * phi) / weight
        phi = phi - mean[BATCH]
        ours = induced_charges(phi, kappa, BATCH, 2)
        cheng = induced_charges(phi, kappa, BATCH, 2, neutral=False)
        for a, b in zip(ours, cheng, strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-15)

    def test_is_the_constrained_minimum_of_the_response_energy(self):
        """Δq minimises Σ [Φ Δq + Δq²/(2κ)] over neutral Δq, and the minimum
        value is U_iq."""
        phi, kappa = potentials()
        dq, energy = induced_charges(phi, kappa, BATCH, 2)

        def response(x):
            return (phi * x + x * x / (2 * kappa)).sum()

        assert torch.allclose(response(dq), energy.sum(), rtol=1e-14)
        g = torch.Generator().manual_seed(1)
        for _ in range(20):
            step = torch.randn(7, generator=g, dtype=DT)
            mean = torch.zeros(2, dtype=DT).index_add(0, BATCH, step) / torch.tensor(
                [3.0, 4.0], dtype=DT
            )
            step = 1e-3 * (step - mean[BATCH])
            assert response(dq + step) > response(dq)

    def test_a_graph_without_hardness_gets_nothing_and_stays_finite(self):
        phi, kappa = potentials()
        kappa = kappa.clone()
        kappa[3:] = 0.0
        kappa.requires_grad_(True)
        dq, energy = induced_charges(phi, kappa, BATCH, 2)
        assert torch.equal(dq[3:], torch.zeros(4, dtype=DT))
        (grad,) = torch.autograd.grad(energy.sum() + dq.sum(), kappa)
        assert bool(torch.isfinite(grad).all())


class TestInducedDipoles:
    def test_isotropic_is_the_scalar_tensor(self):
        g = torch.Generator().manual_seed(0)
        field = torch.randn(5, 3, generator=g, dtype=DT)
        alpha = torch.rand(5, generator=g, dtype=DT)
        tensor = alpha[:, None, None] * torch.eye(3, dtype=DT)
        for a, b in zip(
            induced_dipoles(field, alpha), induced_dipoles(field, tensor), strict=True
        ):
            assert torch.allclose(a, b, rtol=0, atol=1e-15)

    def test_energy_is_minus_half_the_field_work(self):
        g = torch.Generator().manual_seed(0)
        field = torch.randn(5, 3, generator=g, dtype=DT)
        a = torch.randn(5, 3, 3, generator=g, dtype=DT)
        alpha = a @ a.transpose(-1, -2)
        du, energy = induced_dipoles(field, alpha)
        assert torch.allclose(energy, -0.5 * (field * du).sum(-1))
        assert bool((energy <= 0).all())


# ---------------------------------------------------------------- through the sums
def induced_total(pos, q, u, cell, kappa, alpha, neutral=True):
    """E_lr + U_iq + U_iu (e^2/A units, k_e = 1) through the explicit k-sum."""
    out = multipole_reciprocal(pos, q, u, cell, 0.6, 3.0)
    batch = torch.zeros(len(q), dtype=torch.long)
    _, u_iq = induced_charges(out.potential, kappa, batch, 1, neutral=neutral)
    _, u_iu = induced_dipoles(out.field, alpha)
    return out.energy.sum() + u_iq.sum() + u_iu.sum()


def responses(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    kappa = torch.rand(n, generator=g, dtype=DT)
    a = 0.3 * torch.randn(n, 3, 3, generator=g, dtype=DT)
    return kappa, a @ a.transpose(-1, -2)


@pytest.mark.parametrize("neutral", [True, False], ids=["neutral", "cheng"])
def test_force_loss_double_backward_matches_finite_differences(neutral):
    """d/dθ of Σ (F − F*)², θ = q, u, κ, α, against central differences."""
    pos, q, u, cell = random_multipoles(n=5, charge=0.3)
    kappa, alpha = responses(5)
    target = torch.randn(5, 3, generator=torch.Generator().manual_seed(4), dtype=DT)

    def loss(q, u, kappa, alpha):
        p = pos.clone().requires_grad_(True)
        energy = induced_total(p, q, u, cell, kappa, alpha, neutral)
        (grad,) = torch.autograd.grad(energy, p, create_graph=True)
        return ((-grad - target) ** 2).sum()

    params = [t.clone().requires_grad_(True) for t in (q, u, kappa, alpha)]
    analytic = torch.autograd.grad(loss(*params), params)
    h = 1e-6
    for k, base in enumerate((q, u, kappa, alpha)):
        flat = base.reshape(-1)
        numeric = torch.zeros_like(flat)
        for i in range(flat.numel()):
            args = [q, u, kappa, alpha]
            plus, minus = flat.clone(), flat.clone()
            plus[i] += h
            minus[i] -= h
            args[k] = plus.reshape(base.shape)
            up = loss(*args).detach()
            args[k] = minus.reshape(base.shape)
            numeric[i] = (up - loss(*args).detach()) / (2 * h)
        scale = analytic[k].abs().max()
        assert scale > 1e-6
        assert (analytic[k].reshape(-1) - numeric).abs().max() < 1e-6 * max(1.0, scale)


def test_stress_of_the_induced_energies_matches_finite_strain():
    pos, q, u, cell = random_multipoles(n=5, charge=0.3)
    kappa, alpha = responses(5)

    def energy(strain):
        sym = 0.5 * (strain + strain.T)
        return induced_total(pos + pos @ sym, q, u, cell + cell @ sym, kappa, alpha)

    zero = torch.zeros(3, 3, dtype=DT, requires_grad=True)
    (analytic,) = torch.autograd.grad(energy(zero), zero)
    numeric = torch.zeros(3, 3, dtype=DT)
    h = 1e-6
    for a in range(3):
        for b in range(3):
            step = torch.zeros(3, 3, dtype=DT)
            step[a, b] = h
            numeric[a, b] = (energy(step) - energy(-step)) / (2 * h)
    assert analytic.abs().max() > 1e-3
    assert (analytic - numeric).abs().max() < 1e-7

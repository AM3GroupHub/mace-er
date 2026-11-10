"""Charge-plus-dipole PME with Φ and E (mace_lr.lr.multipole_pme), docs/multipoles.md.

Against the explicit torch k-sum for values, and against central differences
of the PME function itself for every derivative the induced terms need in
training: forces, virial, and the force-loss and stress-loss gradients to the
moments, κ and α. scripts/dipole_pme_check.py measures the same quantities
more widely and prints them.

Every nvalchemiops kernel compiles once per device on first use (about a
minute each on a CPU), so run these with ``--device cuda`` where there is one.
"""

from __future__ import annotations

import math

import pytest
import torch

from mace_lr.lr.induced import induced_charges, induced_dipoles
from mace_lr.lr.multipole_pme import multipole_pme, pme_k_squared
from mace_lr.lr.reference import k_cutoff_from_accuracy
from mace_lr.lr.reference.multipole_torch import batched_multipole_reciprocal
from mace_lr.units import COULOMB_CONSTANT_EV_A as KE
from tests.oracles.multipoles import DT, TRICLINIC, random_multipoles

ORTHORHOMBIC = ((9.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 11.0))
ALPHA = 0.5


def fine_mesh(cell, spacing=0.25):
    return tuple(max(int(math.ceil(float(n) / spacing)), 2) for n in cell.norm(dim=-1))


def one_graph(n, device):
    return torch.zeros(n, dtype=torch.int32, device=device)


def reference(pos, q, u, cell, batch):
    return batched_multipole_reciprocal(
        pos,
        q,
        u,
        cell.reshape(-1, 3, 3),
        batch.long(),
        ALPHA,
        k_cutoff_from_accuracy(ALPHA, 1e-12),
    )


def responses(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    kappa = 0.01 + 0.09 * torch.rand(n, generator=g, dtype=DT)
    a = 0.15 * torch.randn(n, 3, 3, generator=g, dtype=DT)
    return kappa.to(device), (a @ a.transpose(-1, -2)).to(device)


def total_energy(pos, q, u, cell, kappa, pol, mesh):
    """E_lr + U_iq + U_iu in eV through PME, one graph."""
    out = multipole_pme(
        pos, q, u, cell[None], one_graph(len(q), pos.device), ALPHA, mesh, 6
    )
    batch = torch.zeros(len(q), dtype=torch.long, device=pos.device)
    _, u_iq = induced_charges(KE * out.potential, kappa, batch, 1)
    _, u_iu = induced_dipoles(KE * out.field, pol)
    return KE * out.energy.sum() + u_iq.sum() + u_iu.sum()


@pytest.fixture
def system(device):
    pos, q, u, cell = random_multipoles(n=6, seed=3, charge=1.3, device=device)
    kappa, pol = responses(6, device)
    return pos, q, u, cell, kappa, pol, fine_mesh(cell)


# ====================================================================
class TestValues:
    @pytest.mark.parametrize("charge", [0.0, 1.3], ids=["neutral", "charged"])
    @pytest.mark.parametrize(
        "rows", [ORTHORHOMBIC, TRICLINIC], ids=["ortho", "triclinic"]
    )
    def test_matches_the_explicit_sum(self, device, rows, charge):
        pos, q, u, cell = random_multipoles(
            n=8, cell=rows, charge=charge, device=device
        )
        batch = one_graph(8, device)
        pme = multipole_pme(
            pos, q, u, cell[None], batch, ALPHA, fine_mesh(cell, 0.2), 6
        )
        ref = reference(pos, q, u, cell, batch)
        assert (
            pme.energy.sum() - ref.energy.sum()
        ).abs() < 1e-6 * ref.energy.abs().sum()
        assert (
            pme.potential - ref.potential
        ).abs().max() < 1e-6 * ref.potential.abs().max()
        assert (pme.field - ref.field).abs().max() < 1e-5 * ref.field.abs().max()

    def test_batched_equals_one_graph_at_a_time(self, device):
        a = random_multipoles(n=8, cell=ORTHORHOMBIC, seed=1, device=device)
        b = random_multipoles(n=6, seed=2, charge=0.8, device=device)
        mesh = (40, 40, 44)
        pos, q, u = (torch.cat([x, y]) for x, y in zip(a[:3], b[:3], strict=True))
        batch = torch.tensor([0] * 8 + [1] * 6, dtype=torch.int32, device=device)
        both = multipole_pme(
            pos, q, u, torch.stack([a[3], b[3]]), batch, ALPHA, mesh, 6
        )
        for g, s in enumerate((a, b)):
            one = multipole_pme(
                *s[:3], s[3][None], one_graph(len(s[1]), device), ALPHA, mesh, 6
            )
            sel = batch.long() == g
            assert torch.allclose(
                both.potential[sel], one.potential, rtol=0, atol=1e-12
            )
            assert torch.allclose(both.field[sel], one.field, rtol=0, atol=1e-12)

    def test_the_library_energy_needs_our_k_squared_on_a_triclinic_cell(self, device):
        """nvalchemiops 0.5.0 builds k = 2π inv(cell)ᵀ m, which is wrong for a
        triclinic cell. With our k² its energy is ours; with its own it is off on a triclinic
        cell. Pinned so that an upstream fix is noticed."""
        from nvalchemiops.torch.interactions.electrostatics.pme_multipole import (
            multipole_pme_reciprocal_space,
        )
        from nvalchemiops.torch.math import FIELD_CONSTANT

        pos, q, u, cell = random_multipoles(n=8, device=device)
        mesh = fine_mesh(cell, 0.2)
        ours = multipole_pme(
            pos, q, u, cell[None], one_graph(8, device), ALPHA, mesh, 6
        )
        packed = torch.cat([q[:, None], u[:, [1, 2, 0]]], dim=1)

        def library(k2):
            return multipole_pme_reciprocal_space(
                pos,
                packed,
                cell,
                sigma=0.0,
                alpha=ALPHA,
                mesh_dimensions=mesh,
                spline_order=6,
                k_squared=k2,
            ).sum() * (4 * math.pi / FIELD_CONSTANT)

        scale = ours.energy.abs().sum()
        fixed = library(pme_k_squared(cell[None], mesh)[0])
        assert (fixed - ours.energy.sum()).abs() < 1e-10 * scale
        assert (library(None) - ours.energy.sum()).abs() > 1e-4 * scale


# ====================================================================
class TestDerivatives:
    def test_forces_match_finite_differences(self, system):
        pos, q, u, cell, kappa, pol, mesh = system
        p = pos.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(total_energy(p, q, u, cell, kappa, pol, mesh), p)
        h = 1e-5
        numeric = torch.zeros_like(pos)
        for i in range(pos.shape[0]):
            for c in range(3):
                plus, minus = pos.clone(), pos.clone()
                plus[i, c] += h
                minus[i, c] -= h
                numeric[i, c] = (
                    total_energy(plus, q, u, cell, kappa, pol, mesh)
                    - total_energy(minus, q, u, cell, kappa, pol, mesh)
                ) / (2 * h)
        assert (grad - numeric).abs().max() < 1e-6 * numeric.abs().max()

    def test_virial_matches_finite_strain(self, system):
        pos, q, u, cell, kappa, pol, mesh = system

        def energy(strain):
            sym = 0.5 * (strain + strain.T)
            return total_energy(
                pos + pos @ sym, q, u, cell + cell @ sym, kappa, pol, mesh
            )

        zero = torch.zeros(3, 3, dtype=DT, device=pos.device, requires_grad=True)
        (grad,) = torch.autograd.grad(energy(zero), zero)
        h = 1e-5
        numeric = torch.zeros(3, 3, dtype=DT, device=pos.device)
        for a in range(3):
            for b in range(3):
                step = torch.zeros(3, 3, dtype=DT, device=pos.device)
                step[a, b] = h
                numeric[a, b] = (energy(step) - energy(-step)) / (2 * h)
        assert (grad - numeric).abs().max() < 1e-5 * numeric.abs().max()

    @pytest.mark.parametrize("kind", ["force", "stress"])
    def test_loss_gradients_match_finite_differences(self, system, kind):
        """d/dθ Σ(F − F*)² and d/dθ Σ(W − W*)², θ = q, u, κ, α: the second
        derivatives force and stress training take."""
        pos, q, u, cell, kappa, pol, mesh = system
        g = torch.Generator().manual_seed(7)
        target_f = torch.randn(pos.shape, generator=g, dtype=DT).to(pos.device)
        target_w = torch.randn((3, 3), generator=g, dtype=DT).to(pos.device)

        def loss(q, u, kappa, pol):
            if kind == "force":
                p = pos.clone().requires_grad_(True)
                e = total_energy(p, q, u, cell, kappa, pol, mesh)
                (grad,) = torch.autograd.grad(e, p, create_graph=True)
                return ((-grad - target_f) ** 2).sum()
            strain = torch.zeros(3, 3, dtype=DT, device=pos.device, requires_grad=True)
            sym = 0.5 * (strain + strain.T)
            e = total_energy(pos + pos @ sym, q, u, cell + cell @ sym, kappa, pol, mesh)
            (grad,) = torch.autograd.grad(e, strain, create_graph=True)
            return ((-grad - target_w) ** 2).sum()

        params = [t.clone().requires_grad_(True) for t in (q, u, kappa, pol)]
        analytic = torch.autograd.grad(loss(*params), params)
        h = 1e-6
        for k, base in enumerate((q, u, kappa, pol)):
            flat = base.reshape(-1)
            numeric = torch.zeros_like(flat)
            for i in range(flat.numel()):
                args = [q, u, kappa, pol]
                plus, minus = flat.clone(), flat.clone()
                plus[i] += h
                minus[i] -= h
                args[k] = plus.reshape(base.shape)
                up = loss(*args).detach()
                args[k] = minus.reshape(base.shape)
                numeric[i] = (up - loss(*args).detach()) / (2 * h)
            scale = numeric.abs().max()
            assert (analytic[k].reshape(-1) - numeric).abs().max() < 1e-5 * scale


# ====================================================================
class TestThroughTheTermAndTheModel:
    """The PME branch of ``LongRangeEnergy.multipoles`` and of MACELR."""

    def test_the_term_matches_the_explicit_sum_on_a_mixed_batch(self, device):
        from mace_lr.lr.term import LongRangeEnergy
        from tests.model_utils import rocksalt_slab, to_batch, water_box, water_cluster

        data = to_batch(
            [water_box(4, 6.0, 0), rocksalt_slab(), water_cluster(3, seed=1)],
            device=device,
        )
        g = torch.Generator().manual_seed(0)
        n = data["positions"].shape[0]
        q = torch.randn(n, generator=g, dtype=DT).to(device)
        u = (0.2 * torch.randn(n, 3, generator=g, dtype=DT)).to(device)
        args = (
            data["positions"],
            q,
            u,
            data["cell"].view(-1, 3, 3),
            data["batch"],
            data["pbc"].view(-1, 3),
        )
        common = dict(alpha=0.5, slab_correction=True, slab_open_axis_length=30.0)
        pme = LongRangeEnergy(method="pme", mesh_spacing=0.2, **common).multipoles(
            *args
        )
        ref = LongRangeEnergy(method="reference", accuracy=1e-12, **common).multipoles(
            *args
        )
        assert (
            pme.potential - ref.potential
        ).abs().max() < 1e-4 * ref.potential.abs().max()
        assert (pme.field - ref.field).abs().max() < 1e-4 * ref.field.abs().max()

    def test_a_model_on_pme_matches_the_same_model_on_the_explicit_sum(self, device):
        from tests.model_utils import to_batch, water_box
        from tests.test_multipole_model import multipole_lr, multipole_model

        model = multipole_model(multipole_lr(method="pme")).to(device)
        data = to_batch([water_box(4, 6.0, 0), water_box(3, 6.0, 1)], device=device)
        pme = model(data, training=True, compute_force=True, compute_virials=True)
        model.set_long_range(method="reference", accuracy=1e-10)
        ref = model(data, training=True, compute_force=True, compute_virials=True)
        for key in ("energy", "forces", "virials", "induced_charges", "field"):
            scale = ref[key].abs().max()
            assert (pme[key] - ref[key]).abs().max() < 1e-4 * scale, key

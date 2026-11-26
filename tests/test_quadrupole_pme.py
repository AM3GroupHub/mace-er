"""Quadrupole PME with Φ, E and ∇E (mace_lr.lr.multipole_pme at l = 2), docs/multipoles.md.

Against the explicit torch k-sum for values, against the library's own l = 2
energy for the convention, and against central differences of the PME
function itself for every derivative training takes: forces, virial, and the
force-loss and stress-loss gradients to q, u, Q, κ and α.

Every nvalchemiops kernel compiles once per device on first use, so run these
with ``--device cuda`` where there is one.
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
from tests.oracles.multipoles import (
    DT,
    TRICLINIC,
    random_multipoles,
    random_quadrupoles,
)

ORTHORHOMBIC = ((9.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 11.0))
ALPHA = 0.5


def fine_mesh(cell, spacing=0.25):
    return tuple(max(int(math.ceil(float(n) / spacing)), 2) for n in cell.norm(dim=-1))


def one_graph(n, device):
    return torch.zeros(n, dtype=torch.int32, device=device)


def setup(n, device, seed=0, **kwargs):
    pos, q, u, cell = random_multipoles(n=n, seed=seed, device=device, **kwargs)
    return pos, q, u, random_quadrupoles(n=n, seed=seed, device=device), cell


def reference(pos, q, u, quad, cell, batch):
    # the quadrupole terms weigh |S(k)|² by k⁴, so the cut is set tighter
    return batched_multipole_reciprocal(
        pos,
        q,
        u,
        cell.reshape(-1, 3, 3),
        batch.long(),
        ALPHA,
        k_cutoff_from_accuracy(ALPHA, 1e-16),
        quadrupoles=quad,
    )


def responses(n, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    kappa = 0.01 + 0.09 * torch.rand(n, generator=g, dtype=DT)
    a = 0.15 * torch.randn(n, 3, 3, generator=g, dtype=DT)
    return kappa.to(device), (a @ a.transpose(-1, -2)).to(device)


def total_energy(pos, q, u, quad, cell, kappa, pol, mesh):
    """E_lr + U_iq + U_iu in eV through PME, one graph, the quadrupoles' Φ and E included."""
    out = multipole_pme(
        pos,
        q,
        u,
        cell[None],
        one_graph(len(q), pos.device),
        ALPHA,
        mesh,
        6,
        quadrupoles=quad,
    )
    batch = torch.zeros(len(q), dtype=torch.long, device=pos.device)
    _, u_iq = induced_charges(KE * out.potential, kappa, batch, 1)
    _, u_iu = induced_dipoles(KE * out.field, pol)
    return KE * out.energy.sum() + u_iq.sum() + u_iu.sum()


@pytest.fixture
def system(device):
    pos, q, u, quad, cell = setup(6, device, seed=3, charge=1.3)
    kappa, pol = responses(6, device)
    return pos, q, u, quad, cell, kappa, pol, fine_mesh(cell)


def rel_max(a, b):
    return float((a - b).abs().max() / b.abs().max())


# ====================================================================
class TestValues:
    @pytest.mark.parametrize("charge", [0.0, 1.3], ids=["neutral", "charged"])
    @pytest.mark.parametrize(
        "rows", [ORTHORHOMBIC, TRICLINIC], ids=["ortho", "triclinic"]
    )
    def test_matches_the_explicit_sum(self, device, rows, charge):
        pos, q, u, quad, cell = setup(8, device, cell=rows, charge=charge)
        batch = one_graph(8, device)
        pme = multipole_pme(
            pos,
            q,
            u,
            cell[None],
            batch,
            ALPHA,
            fine_mesh(cell, 0.2),
            6,
            quadrupoles=quad,
        )
        ref = reference(pos, q, u, quad, cell, batch)
        assert (
            pme.energy.sum() - ref.energy.sum()
        ).abs() < 1e-6 * ref.energy.abs().sum()
        assert rel_max(pme.potential, ref.potential) < 1e-6
        assert rel_max(pme.field, ref.field) < 1e-5
        assert rel_max(pme.field_gradient, ref.field_gradient) < 1e-4

    def test_zero_quadrupoles_at_l2_give_the_l1_result(self, device):
        pos, q, u, quad, cell = setup(8, device, charge=0.6)
        batch, mesh = one_graph(8, device), fine_mesh(cell, 0.3)
        l1 = multipole_pme(pos, q, u, cell[None], batch, ALPHA, mesh, 6)
        assert l1.field_gradient is None
        l2 = multipole_pme(
            pos,
            q,
            u,
            cell[None],
            batch,
            ALPHA,
            mesh,
            6,
            quadrupoles=torch.zeros_like(quad),
        )
        for a, b in zip(l1[:3], l2[:3], strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-12)

    def test_batched_equals_one_graph_at_a_time(self, device):
        a = setup(8, device, seed=1, cell=ORTHORHOMBIC)
        b = setup(6, device, seed=2, charge=0.8)
        mesh = (40, 40, 44)
        pos, q, u, quad = (torch.cat([x, y]) for x, y in zip(a[:4], b[:4], strict=True))
        batch = torch.tensor([0] * 8 + [1] * 6, dtype=torch.int32, device=device)
        both = multipole_pme(
            pos,
            q,
            u,
            torch.stack([a[4], b[4]]),
            batch,
            ALPHA,
            mesh,
            6,
            quadrupoles=quad,
        )
        for g, s in enumerate((a, b)):
            one = multipole_pme(
                *s[:3],
                s[4][None],
                one_graph(len(s[1]), device),
                ALPHA,
                mesh,
                6,
                quadrupoles=s[3],
            )
            sel = batch.long() == g
            assert torch.allclose(
                both.potential[sel], one.potential, rtol=0, atol=1e-12
            )
            assert torch.allclose(
                both.field_gradient[sel], one.field_gradient, rtol=0, atol=1e-11
            )

    def test_the_library_l2_energy_is_ours(self, device):
        """nvalchemiops' own ``multipole_pme_reciprocal_space`` with nine packed
        channels (its Q convention) and our k² gives our energy: its l = 2
        spread takes the paper's Q unchanged."""
        from nvalchemiops.torch.interactions.electrostatics._multipole_moments import (
            cartesian_quadrupole_to_e3nn,
        )
        from nvalchemiops.torch.interactions.electrostatics.pme_multipole import (
            multipole_pme_reciprocal_space,
        )
        from nvalchemiops.torch.math import FIELD_CONSTANT

        pos, q, u, quad, cell = setup(8, device, charge=0.0)
        mesh = fine_mesh(cell, 0.2)
        ours = multipole_pme(
            pos,
            q,
            u,
            cell[None],
            one_graph(8, device),
            ALPHA,
            mesh,
            6,
            quadrupoles=quad,
        )
        packed = torch.cat(
            [q[:, None], u[:, [1, 2, 0]], cartesian_quadrupole_to_e3nn(quad)], dim=1
        )
        library = multipole_pme_reciprocal_space(
            pos,
            packed,
            cell,
            sigma=0.0,
            alpha=ALPHA,
            mesh_dimensions=mesh,
            spline_order=6,
            k_squared=pme_k_squared(cell[None], mesh)[0],
        ).sum() * (4 * math.pi / FIELD_CONSTANT)
        assert (library - ours.energy.sum()).abs() < 1e-10 * ours.energy.abs().sum()

    def test_low_spline_orders_are_refused(self, device):
        pos, q, u, quad, cell = setup(4, device)
        with pytest.raises(ValueError, match="spline_order >= 5"):
            multipole_pme(
                pos,
                q,
                u,
                cell[None],
                one_graph(4, device),
                ALPHA,
                (20, 20, 20),
                4,
                quadrupoles=quad,
            )


# ====================================================================
class TestDerivatives:
    def test_forces_match_finite_differences(self, system):
        pos, q, u, quad, cell, kappa, pol, mesh = system
        p = pos.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(
            total_energy(p, q, u, quad, cell, kappa, pol, mesh), p
        )
        h = 1e-5
        numeric = torch.zeros_like(pos)
        for i in range(pos.shape[0]):
            for c in range(3):
                plus, minus = pos.clone(), pos.clone()
                plus[i, c] += h
                minus[i, c] -= h
                numeric[i, c] = (
                    total_energy(plus, q, u, quad, cell, kappa, pol, mesh)
                    - total_energy(minus, q, u, quad, cell, kappa, pol, mesh)
                ) / (2 * h)
        assert (grad - numeric).abs().max() < 1e-6 * numeric.abs().max()

    def test_virial_matches_finite_strain(self, system):
        """Under a strain the atoms' moments stay as they are, as the model's
        readouts give them for a fixed environment."""
        pos, q, u, quad, cell, kappa, pol, mesh = system

        def energy(strain):
            sym = 0.5 * (strain + strain.T)
            return total_energy(
                pos + pos @ sym, q, u, quad, cell + cell @ sym, kappa, pol, mesh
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
        """d/dθ Σ(F − F*)² and d/dθ Σ(W − W*)², θ = q, u, Q, κ, α."""
        pos, q, u, quad, cell, kappa, pol, mesh = system
        g = torch.Generator().manual_seed(7)
        target_f = torch.randn(pos.shape, generator=g, dtype=DT).to(pos.device)
        target_w = torch.randn((3, 3), generator=g, dtype=DT).to(pos.device)

        def loss(q, u, quad, kappa, pol):
            if kind == "force":
                p = pos.clone().requires_grad_(True)
                e = total_energy(p, q, u, quad, cell, kappa, pol, mesh)
                (grad,) = torch.autograd.grad(e, p, create_graph=True)
                return ((-grad - target_f) ** 2).sum()
            strain = torch.zeros(3, 3, dtype=DT, device=pos.device, requires_grad=True)
            sym = 0.5 * (strain + strain.T)
            e = total_energy(
                pos + pos @ sym, q, u, quad, cell + cell @ sym, kappa, pol, mesh
            )
            (grad,) = torch.autograd.grad(e, strain, create_graph=True)
            return ((-grad - target_w) ** 2).sum()

        bases = (q, u, quad, kappa, pol)
        params = [t.clone().requires_grad_(True) for t in bases]
        analytic = torch.autograd.grad(loss(*params), params)
        h = 1e-6
        for k, base in enumerate(bases):
            flat = base.reshape(-1)
            numeric = torch.zeros_like(flat)
            for i in range(flat.numel()):
                args = list(bases)
                plus, minus = flat.clone(), flat.clone()
                plus[i] += h
                minus[i] -= h
                args[k] = plus.reshape(base.shape)
                up = loss(*args).detach()
                args[k] = minus.reshape(base.shape)
                numeric[i] = (up - loss(*args).detach()) / (2 * h)
            if k == 2:
                # the sums use Q's symmetric traceless part: compare that part
                numeric = traceless_gradient(numeric.reshape(base.shape)).reshape(-1)
            scale = numeric.abs().max()
            assert (analytic[k].reshape(-1) - numeric).abs().max() < 1e-5 * scale, k


def traceless_gradient(g):
    """The gradient a function of Q's symmetric traceless part has: that part of ``g``."""
    from mace_lr.lr.reference.multipole_torch import traceless

    return traceless(g)


# ====================================================================
class TestThroughTheTerm:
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
        quad = random_quadrupoles(n=n, seed=4, device=device)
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
            *args, quadrupoles=quad
        )
        ref = LongRangeEnergy(method="reference", accuracy=1e-16, **common).multipoles(
            *args, quadrupoles=quad
        )
        assert rel_max(pme.potential, ref.potential) < 1e-4
        assert rel_max(pme.field, ref.field) < 1e-4
        assert rel_max(pme.field_gradient, ref.field_gradient) < 1e-3
        plain = LongRangeEnergy(method="pme", mesh_spacing=0.2, **common).multipoles(
            *args
        )
        assert plain.field_gradient is None
        assert not torch.allclose(plain.potential, pme.potential)

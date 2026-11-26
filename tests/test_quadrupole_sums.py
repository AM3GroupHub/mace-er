"""The pure-torch sums with point quadrupoles (docs/multipoles.md).

Each quadrupole sum is checked against references that share no code with
it: the charge-only functions with every quadrupole replaced by six close
point charges, the alpha-independence of the full Ewald energy with a
real-space loop whose kernel derivatives come from autograd, the multipole
operators applied pair by pair (autograd kernel derivatives again), and the
limits that connect the boundary conditions. Potentials, fields and field
gradients are checked against autograd of the energies they come with. All
float64 on the CPU, seconds.
"""

from __future__ import annotations

import math

import pytest
import torch

from mace_lr.lr.reference import k_cutoff_from_accuracy
from mace_lr.lr.reference.multipole_torch import (
    batched_multipole_reciprocal,
    isolated_multipole,
    multipole_reciprocal,
    multipole_slab_correction,
    quadrupole_self_coefficient,
    traceless,
)
from tests.oracles.multipoles import (
    DT,
    pair_loop_isolated_quadrupoles,
    quadrupoles_as_point_charges,
    random_multipoles,
    random_quadrupoles,
    realspace_erfc_quadrupole_energy,
)

ORTHORHOMBIC = ((9.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 11.0))
CUBE4 = ((4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0))
SQRT_PI = math.sqrt(math.pi)


def setup(n=6, seed=0, **kwargs):
    pos, q, u, cell = random_multipoles(n=n, seed=seed, **kwargs)
    return pos, q, u, random_quadrupoles(n=n, seed=seed), cell


def derivatives(fn, q, u, quad):
    """``(dE/dq, dE/du, dE/dQ)`` of ``fn(q, u, Q).energy.sum()``."""
    leaves = [t.clone().requires_grad_(True) for t in (q, u, quad)]
    return torch.autograd.grad(fn(*leaves).energy.sum(), leaves)


def check_derivatives(out, grads, q, u, quad, atol=1e-12):
    gq, gu, gQ = grads
    assert torch.allclose(out.potential, gq, rtol=0, atol=atol)
    assert torch.allclose(out.field, -gu, rtol=0, atol=atol)
    # the sums project Q onto its traceless part, so dE/dQ is traceless too
    assert torch.allclose(out.field_gradient, -2.0 * gQ, rtol=0, atol=atol)
    assert torch.allclose(
        out.field_gradient.diagonal(dim1=-2, dim2=-1).sum(-1),
        torch.zeros_like(q),
        atol=1e-12,
    )


def raw_self_energy(alpha, q, u=None, quad=None):
    """The Gaussian self energies the reciprocal sum subtracts."""
    energy = (alpha / SQRT_PI) * (q * q).sum()
    if u is not None:
        energy = energy + (2.0 * alpha**3 / (3.0 * SQRT_PI)) * (u * u).sum()
    if quad is not None:
        energy = energy + quadrupole_self_coefficient(alpha) * (quad * quad).sum()
    return energy


# ====================================================================
class TestReciprocal:
    @pytest.mark.parametrize("charge", [0.0, 1.3])
    def test_without_quadrupoles_nothing_changes(self, charge):
        pos, q, u, quad, cell = setup(charge=charge)
        plain = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0)
        assert plain.field_gradient is None
        zero = multipole_reciprocal(
            pos, q, u, cell, 0.5, 4.0, quadrupoles=torch.zeros_like(quad)
        )
        for a, b in zip(plain[:3], zero[:3], strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("charge", [0.0, 1.3])
    def test_outputs_are_derivatives_of_the_energy(self, charge):
        pos, q, u, quad, cell = setup(charge=charge)
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0, quadrupoles=quad)
        grads = derivatives(
            lambda q, u, Q: multipole_reciprocal(
                pos, q, u, cell, 0.5, 4.0, quadrupoles=Q
            ),
            q,
            u,
            quad,
        )
        check_derivatives(out, grads, q, u, quad)
        euler = 0.5 * (
            q @ out.potential
            - (u * out.field).sum()
            - 0.5 * (quad * out.field_gradient).sum()
        )
        assert torch.allclose(out.energy.sum(), euler, rtol=1e-13, atol=0)

    def test_the_trace_of_q_is_ignored(self):
        pos, q, u, quad, cell = setup()
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0, quadrupoles=quad)
        shifted = quad + 0.7 * torch.eye(3, dtype=DT)
        again = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0, quadrupoles=shifted)
        for a, b in zip(out, again, strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("charge", [0.0, 1.3], ids=["neutral", "charged"])
    @pytest.mark.parametrize("cell", [ORTHORHOMBIC, None], ids=["ortho", "triclinic"])
    def test_the_full_ewald_energy_does_not_depend_on_alpha(self, charge, cell):
        """real(erfc, autograd kernels) + recip − self − background is the
        lattice sum in tinfoil boundary conditions: the split must cancel.
        A traceless Q needs no background term of its own, charged or not."""
        kwargs = (
            {"charge": charge} if cell is None else {"charge": charge, "cell": cell}
        )
        pos, q, u, quad, cell = setup(n=5, seed=3, **kwargs)
        totals = []
        for alpha in (0.35, 0.5, 0.7):
            k_cutoff = k_cutoff_from_accuracy(alpha, 1e-15)
            recip = multipole_reciprocal(
                pos, q, u, cell, alpha, k_cutoff, quadrupoles=quad
            ).energy.sum()
            real = realspace_erfc_quadrupole_energy(
                pos, q, u, quad, cell, alpha, 6.0 / alpha
            )
            totals.append(float(recip) + real)
        spread = max(totals) - min(totals)
        assert spread < 1e-10 * max(abs(t) for t in totals)
        # the quadrupoles matter: without them the total moves by far more
        recip0 = multipole_reciprocal(pos, q, u, cell, 0.5, 9.0).energy.sum()
        real0 = realspace_erfc_quadrupole_energy(pos, q, u, 0 * quad, cell, 0.5, 12.0)
        assert abs(float(recip0) + real0 - totals[1]) > 1e5 * spread

    def test_quadrupoles_are_the_limit_of_point_charges(self):
        """Raw k-sums (self terms added back) of the quadrupoles and of six
        charges each agree to O(d²); so do the potentials at the atoms."""
        pos, q, u, quad, cell = setup(charge=0.7)
        alpha, k_cutoff = 0.5, 5.0
        multi = multipole_reciprocal(pos, q, u, cell, alpha, k_cutoff, quadrupoles=quad)
        raw_multi = multi.energy.sum() + raw_self_energy(alpha, q, u, quad)
        errors = []
        for d in (0.02, 0.01):
            sats, sat_q = quadrupoles_as_point_charges(pos, quad, d)
            sites = torch.cat([pos, sats])
            charges = torch.cat([q, sat_q]).clone().requires_grad_(True)
            dipoles = torch.cat([u, torch.zeros_like(sats)])
            part = multipole_reciprocal(sites, charges, dipoles, cell, alpha, k_cutoff)
            raw_pc = (
                part.energy.sum() + raw_self_energy(alpha, charges, dipoles)
            ).detach()
            errors.append(
                (
                    float((raw_pc - raw_multi).abs()),
                    float((part.potential[: len(q)] - multi.potential).abs().max()),
                    float((part.field[: len(q)] - multi.field).abs().max()),
                )
            )
        for big, small in zip(errors[0], errors[1], strict=True):
            assert small < 1e-3
            assert 3.0 < big / small < 5.0  # second order in d

    def test_rotating_everything_rotates_the_outputs(self):
        pos, q, u, quad, cell = setup()
        rot = torch.linalg.qr(torch.randn(3, 3, dtype=DT))[0]
        if torch.det(rot) < 0:
            rot = -rot
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0, quadrupoles=quad)
        turned = multipole_reciprocal(
            pos @ rot.T,
            q,
            u @ rot.T,
            cell @ rot.T,
            0.5,
            4.0,
            quadrupoles=rot @ quad @ rot.T,
        )
        assert torch.allclose(turned.energy, out.energy, rtol=0, atol=1e-12)
        assert torch.allclose(turned.potential, out.potential, rtol=0, atol=1e-12)
        assert torch.allclose(turned.field, out.field @ rot.T, rtol=0, atol=1e-12)
        assert torch.allclose(
            turned.field_gradient, rot @ out.field_gradient @ rot.T, rtol=0, atol=1e-12
        )

    def test_batched_equals_one_graph_at_a_time(self):
        a = setup(n=5, seed=1)
        b = setup(n=7, seed=2, cell=ORTHORHOMBIC, charge=0.4)
        cat = [torch.cat([x, y]) for x, y in zip(a[:4], b[:4], strict=True)]
        batch = torch.tensor([0] * 5 + [1] * 7)
        out = batched_multipole_reciprocal(
            cat[0],
            cat[1],
            cat[2],
            torch.stack([a[4], b[4]]),
            batch,
            0.5,
            4.0,
            quadrupoles=cat[3],
        )
        for g, (p, qq, uu, QQ, c) in enumerate((a, b)):
            one = multipole_reciprocal(p, qq, uu, c, 0.5, 4.0, quadrupoles=QQ)
            sel = batch == g
            assert torch.equal(out.energy[sel], one.energy)
            assert torch.equal(out.field_gradient[sel], one.field_gradient)

    def test_second_derivatives_including_the_cell(self):
        pos, q, u, quad, cell = setup(n=3)
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u, quad, cell))

        def fn(p, q, u, Q, c):
            out = multipole_reciprocal(p, q, u, c, 0.6, 2.5, quadrupoles=Q)
            return out.energy.sum(), out.potential, out.field, out.field_gradient

        assert torch.autograd.gradgradcheck(fn, inputs, eps=1e-6, atol=1e-6)


# ====================================================================
class TestSlab:
    def slab(self, charge=0.0, seed=0, length=40.0):
        pos, q, u, quad, _ = setup(
            n=6,
            seed=seed,
            charge=charge,
            cell=((6.0, 0, 0), (1.0, 6.5, 0), (0, 0, 3.0)),
        )
        cell = torch.tensor(((6.0, 0, 0), (1.0, 6.5, 0), (0, 0, length)), dtype=DT)
        return pos, q, u, quad, cell

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_without_quadrupoles_nothing_changes(self, charge):
        pos, q, u, quad, cell = self.slab(charge)
        plain = multipole_slab_correction(pos, q, u, cell, 2)
        zero = multipole_slab_correction(pos, q, u, cell, 2, quadrupoles=0 * quad)
        for a, b in zip(plain[:3], zero[:3], strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_outputs_are_derivatives_of_the_energy(self, charge):
        pos, q, u, quad, cell = self.slab(charge)
        out = multipole_slab_correction(pos, q, u, cell, 2, quadrupoles=quad)
        grads = derivatives(
            lambda q, u, Q: multipole_slab_correction(
                pos, q, u, cell, 2, quadrupoles=Q
            ),
            q,
            u,
            quad,
        )
        check_derivatives(out, grads, q, u, quad)

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_quadrupoles_are_point_charges_exactly(self, charge):
        """The six charges have exactly the quadrupole's first and second
        moments along the normal, so the charge-only correction is the same."""
        pos, q, u, quad, cell = self.slab(charge)
        sats, sat_q = quadrupoles_as_point_charges(pos, quad, 0.05)
        got = multipole_slab_correction(pos, q, u, cell, 2, quadrupoles=quad)
        pc = multipole_slab_correction(
            torch.cat([pos, sats]),
            torch.cat([q, sat_q]),
            torch.cat([u, torch.zeros_like(sats)]),
            cell,
            2,
        )
        assert torch.allclose(got.energy.sum(), pc.energy.sum(), rtol=1e-12, atol=1e-13)
        assert torch.allclose(got.potential, pc.potential[: len(q)], rtol=0, atol=1e-12)

    def test_a_film_with_quadrupoles_does_not_feel_the_vacuum(self):
        results = []
        for length in (30.0, 45.0, 60.0):
            pos, q, u, quad, cell = self.slab(length=length)
            k_cutoff = k_cutoff_from_accuracy(0.5, 1e-13)
            recip = multipole_reciprocal(
                pos, q, u, cell, 0.5, k_cutoff, quadrupoles=quad
            )
            slab = multipole_slab_correction(pos, q, u, cell, 2, quadrupoles=quad)
            results.append(
                (
                    recip.energy.sum() + slab.energy.sum(),
                    recip.field + slab.field,
                    recip.field_gradient + slab.field_gradient,
                )
            )
        for energy, field, grad in results[1:]:
            assert abs(float(energy - results[0][0])) < 1e-9
            assert (field - results[0][1]).abs().max() < 1e-9
            assert (grad - results[0][2]).abs().max() < 1e-9


# ====================================================================
class TestIsolated:
    def test_without_quadrupoles_nothing_changes(self):
        pos, q, u, quad, _ = setup()
        plain = isolated_multipole(pos, q, u, 0.5)
        zero = isolated_multipole(pos, q, u, 0.5, quadrupoles=0 * quad)
        for a, b in zip(plain[:3], zero[:3], strict=True):
            assert torch.allclose(a, b, rtol=0, atol=1e-14)

    def test_matches_the_multipole_operators_pair_by_pair(self):
        a = setup(n=4, seed=1, cell=((5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0)))
        b = setup(n=3, seed=2, cell=CUBE4)
        cat = [torch.cat([x, y]) for x, y in zip(a[:4], b[:4], strict=True)]
        batch = torch.tensor([0] * 4 + [1] * 3)
        out = isolated_multipole(*cat[:3], 0.7, batch=batch, quadrupoles=cat[3])
        energy, potential, field, grad = pair_loop_isolated_quadrupoles(
            *cat, 0.7, batch=batch
        )
        assert torch.allclose(out.energy, energy, atol=1e-12)
        assert torch.allclose(out.potential, potential, atol=1e-12)
        assert torch.allclose(out.field, field, atol=1e-12)
        assert torch.allclose(out.field_gradient, traceless(grad), atol=1e-12)

    def test_outputs_are_derivatives_of_the_energy(self):
        pos, q, u, quad, _ = setup(cell=CUBE4)
        out = isolated_multipole(pos, q, u, 0.7, quadrupoles=quad)
        grads = derivatives(
            lambda q, u, Q: isolated_multipole(pos, q, u, 0.7, quadrupoles=Q),
            q,
            u,
            quad,
        )
        check_derivatives(out, grads, q, u, quad)

    def test_quadrupoles_are_the_limit_of_point_charges(self):
        pos, q, u, quad, _ = setup(cell=CUBE4)
        alpha = 0.6
        multi = isolated_multipole(pos, q, u, alpha, quadrupoles=quad)
        errors = []
        for d in (0.02, 0.01):
            sats, sat_q = quadrupoles_as_point_charges(pos, quad, d)
            n = len(q)
            sites = torch.cat([pos, sats])
            charges = torch.cat([q, sat_q])
            dipoles = torch.cat([u, torch.zeros_like(sats)])
            owner = torch.cat([torch.arange(n)] + [torch.arange(n)] * 6)
            total = isolated_multipole(sites, charges, dipoles, alpha)
            # take out each atom's own seven sites' mutual energy, which a
            # point multipole lacks
            inner = isolated_multipole(sites, charges, dipoles, alpha, batch=owner)
            errors.append(
                (
                    float(
                        (
                            total.energy.sum() - inner.energy.sum() - multi.energy.sum()
                        ).abs()
                    ),
                    float(
                        (total.potential[:n] - inner.potential[:n] - multi.potential)
                        .abs()
                        .max()
                    ),
                )
            )
        for big, small in zip(errors[0], errors[1], strict=True):
            assert small < 1e-3
            assert 3.0 < big / small < 5.0

    def test_a_cluster_in_a_growing_box_converges_onto_it(self):
        """recip − self = isolated − 2πM²/(3V) + O(L⁻⁵) for a neutral cluster
        in a cube, with quadrupoles too (they carry no dipole moment)."""
        pos, q, u, quad, _ = setup(cell=CUBE4)
        alpha = 0.5
        iso = isolated_multipole(pos, q, u, alpha, quadrupoles=quad)
        moment = (q[:, None] * pos + u).sum(0)
        errors = []
        for length in (24.0, 48.0):
            cell = torch.eye(3, dtype=DT) * length
            volume = length**3
            k_cutoff = k_cutoff_from_accuracy(alpha, 1e-12)
            per = multipole_reciprocal(
                pos, q, u, cell, alpha, k_cutoff, quadrupoles=quad
            )
            energy = per.energy.sum() + 2 * math.pi * (moment @ moment) / (3 * volume)
            field = per.field - 4 * math.pi * moment / (3 * volume)
            errors.append(
                (
                    float((energy - iso.energy.sum()).abs()),
                    float((field - iso.field).abs().max()),
                    float((per.field_gradient - iso.field_gradient).abs().max()),
                )
            )
        for coarse, fine in zip(errors[0], errors[1], strict=True):
            assert fine < 1e-5
            assert 20.0 < coarse / fine < 45.0

    def test_coincident_atoms_stay_finite_to_second_order(self):
        pos, q, u, quad, _ = setup(n=3, cell=((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0)))
        pos = pos.clone()
        pos[1] = pos[0] + 1e-9
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u, quad))
        out = isolated_multipole(*inputs[:3], 0.7, quadrupoles=inputs[3])
        assert all(bool(torch.isfinite(t).all()) for t in out)
        (forces,) = torch.autograd.grad(out.energy.sum(), inputs[0], create_graph=True)
        (curv,) = torch.autograd.grad(forces.sum(), inputs[0])
        assert bool(torch.isfinite(forces).all()) and bool(torch.isfinite(curv).all())

    def test_second_derivatives(self):
        pos, q, u, quad, _ = setup(n=4, cell=((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0)))
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u, quad))

        def fn(p, q, u, Q):
            out = isolated_multipole(p, q, u, 0.7, quadrupoles=Q)
            return out.energy.sum(), out.potential, out.field, out.field_gradient

        assert torch.autograd.gradgradcheck(fn, inputs, eps=1e-6, atol=1e-6)


def test_the_self_coefficient_is_the_libraries():
    """2α⁵/(5√π): LES's ‖Q‖²/(10 σ⁵ (2π)^{3/2}) × 2π at σ = 1/(√2 α)."""
    alpha = 0.71
    sigma = 1.0 / (math.sqrt(2.0) * alpha)
    les = 2.0 * math.pi / (10.0 * sigma**5 * (2.0 * math.pi) ** 1.5)
    assert abs(quadrupole_self_coefficient(alpha) - les) < 1e-14

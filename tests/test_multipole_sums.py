"""The pure-torch charge-plus-dipole sums (docs/multipoles.md; the isolated sum is the paper's Eqs. 32-34).

Each sum is checked against references that share no code with it: the
charge-only functions with every dipole replaced by a close charge pair, the
alpha-independence of the full Ewald energy with an independent real-space
loop, Appendix B's pair formula evaluated one pair at a time, and the limits
that connect the three boundary conditions (a cluster in a growing box, a
film with a growing vacuum). Potentials and fields are checked against
autograd of the energies they come with. All float64 on the CPU, seconds.
"""

from __future__ import annotations

import math

import pytest
import torch

from mace_er.lr.reference import (
    isolated_erf_energy_per_atom,
    k_cutoff_from_accuracy,
    reciprocal_energy_per_atom,
    slab_correction_per_atom,
)
from mace_er.lr.reference.multipole_torch import (
    batched_multipole_reciprocal,
    erf_pair_kernels,
    isolated_multipole,
    multipole_reciprocal,
    multipole_slab_correction,
)
from tests.oracles.multipoles import (
    DT,
    dipoles_as_charge_pairs,
    pair_loop_isolated,
    random_multipoles,
    realspace_erfc_multipole_energy,
)

ORTHORHOMBIC = ((9.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 11.0))
SQRT_PI = math.sqrt(math.pi)


def derivatives(fn, q, u):
    """``(dE/dq, dE/du)`` of ``fn(q, u).energy.sum()``."""
    q = q.clone().requires_grad_(True)
    u = u.clone().requires_grad_(True)
    return torch.autograd.grad(fn(q, u).energy.sum(), (q, u))


def raw_self_energy(alpha, q, u=None):
    """The Gaussian self energies the reciprocal sum subtracts."""
    energy = (alpha / SQRT_PI) * (q * q).sum()
    if u is not None:
        energy = energy + (2.0 * alpha**3 / (3.0 * SQRT_PI)) * (u * u).sum()
    return energy


# ====================================================================
class TestReciprocal:
    @pytest.mark.parametrize("charge", [0.0, 1.3])
    def test_charges_alone_give_the_charge_term(self, charge):
        pos, q, u, cell = random_multipoles(charge=charge)
        expected = reciprocal_energy_per_atom(pos, q, cell, 0.5, 4.0)
        for dipoles in (None, torch.zeros_like(u)):
            got = multipole_reciprocal(pos, q, dipoles, cell, 0.5, 4.0)
            assert torch.allclose(got.energy, expected, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("charge", [0.0, 1.3])
    def test_potential_and_field_are_derivatives_of_the_energy(self, charge):
        pos, q, u, cell = random_multipoles(charge=charge)
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0)
        gq, gu = derivatives(
            lambda q, u: multipole_reciprocal(pos, q, u, cell, 0.5, 4.0), q, u
        )
        assert torch.allclose(out.potential, gq, rtol=0, atol=1e-13)
        assert torch.allclose(out.field, -gu, rtol=0, atol=1e-13)
        assert torch.allclose(
            out.energy.sum(), 0.5 * (q @ out.potential - (u * out.field).sum())
        )

    @pytest.mark.parametrize("charge", [0.0, 1.3], ids=["neutral", "charged"])
    @pytest.mark.parametrize("cell", [ORTHORHOMBIC, None], ids=["ortho", "triclinic"])
    def test_the_full_ewald_energy_does_not_depend_on_alpha(self, charge, cell):
        """real(erfc, independent loop) + recip − self − background is the
        conditionally convergent lattice sum in tinfoil boundary conditions:
        the split parameter must cancel."""
        kwargs = (
            {"charge": charge} if cell is None else {"charge": charge, "cell": cell}
        )
        pos, q, u, cell = random_multipoles(n=5, seed=3, **kwargs)
        totals = []
        for alpha in (0.35, 0.5, 0.7):
            k_cutoff = k_cutoff_from_accuracy(alpha, 1e-15)
            recip = multipole_reciprocal(pos, q, u, cell, alpha, k_cutoff).energy.sum()
            real = realspace_erfc_multipole_energy(pos, q, u, cell, alpha, 6.0 / alpha)
            totals.append(float(recip) + real)
        assert max(totals) - min(totals) < 1e-10 * max(abs(t) for t in totals)
        # the dipoles matter: without them the total moves by far more
        recip0 = multipole_reciprocal(pos, q, None, cell, 0.5, 9.0).energy.sum()
        real0 = realspace_erfc_multipole_energy(pos, q, 0 * u, cell, 0.5, 12.0)
        assert abs(float(recip0) + real0 - totals[1]) > 1e5 * (
            max(totals) - min(totals)
        )

    def test_dipoles_are_the_limit_of_charge_pairs(self):
        """Raw k-sums (self terms added back) of a dipole and of ±|u|/d at ±d/2
        agree to O(d²); so do the potentials at the atoms."""
        pos, q, u, cell = random_multipoles(charge=0.7)
        alpha, k_cutoff = 0.5, 5.0
        multi = multipole_reciprocal(pos, q, u, cell, alpha, k_cutoff)
        raw_multi = multi.energy.sum() + raw_self_energy(alpha, q, u)
        errors = []
        for d in (2e-3, 1e-3):
            sites, charges = dipoles_as_charge_pairs(pos, q, u, d)
            charges = charges.clone().requires_grad_(True)
            energy = reciprocal_energy_per_atom(sites, charges, cell, alpha, k_cutoff)
            (phi,) = torch.autograd.grad(energy.sum(), charges)
            raw_pairs = (energy.sum() + raw_self_energy(alpha, charges)).detach()
            errors.append(
                (
                    float((raw_pairs - raw_multi).abs()),
                    float((phi[: len(q)] - multi.potential).abs().max()),
                )
            )
        for big, small in zip(errors[0], errors[1], strict=True):
            assert small < 1e-6
            assert 3.0 < big / small < 5.0  # second order in d

    def test_rotating_everything_rotates_the_field(self):
        pos, q, u, cell = random_multipoles()
        rotation = torch.linalg.qr(torch.randn(3, 3, dtype=DT))[0]
        if torch.det(rotation) < 0:
            rotation = -rotation
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0)
        turned = multipole_reciprocal(
            pos @ rotation.T, q, u @ rotation.T, cell @ rotation.T, 0.5, 4.0
        )
        assert torch.allclose(turned.energy, out.energy, rtol=0, atol=1e-12)
        assert torch.allclose(turned.potential, out.potential, rtol=0, atol=1e-12)
        assert torch.allclose(turned.field, out.field @ rotation.T, rtol=0, atol=1e-12)

    def test_lattice_translation_and_shift_change_nothing(self):
        pos, q, u, cell = random_multipoles()
        out = multipole_reciprocal(pos, q, u, cell, 0.5, 4.0)
        moved = pos.clone()
        moved[2] += cell[1] - 2 * cell[2]
        for p in (moved, pos + torch.tensor([0.3, -1.1, 2.0], dtype=DT)):
            again = multipole_reciprocal(p, q, u, cell, 0.5, 4.0)
            assert torch.allclose(again.energy, out.energy, rtol=0, atol=1e-12)
            assert torch.allclose(again.field, out.field, rtol=0, atol=1e-12)

    def test_batched_equals_one_graph_at_a_time(self):
        a = random_multipoles(n=5, seed=1)
        b = random_multipoles(n=7, seed=2, cell=ORTHORHOMBIC, charge=0.4)
        pos = torch.cat([a[0], b[0]])
        q = torch.cat([a[1], b[1]])
        u = torch.cat([a[2], b[2]])
        batch = torch.tensor([0] * 5 + [1] * 7)
        out = batched_multipole_reciprocal(
            pos, q, u, torch.stack([a[3], b[3]]), batch, 0.5, 4.0
        )
        for g, (p, qq, uu, c) in enumerate((a, b)):
            one = multipole_reciprocal(p, qq, uu, c, 0.5, 4.0)
            sel = batch == g
            assert torch.equal(out.energy[sel], one.energy)
            assert torch.equal(out.field[sel], one.field)

    def test_second_derivatives_including_the_cell(self):
        pos, q, u, cell = random_multipoles(n=3)
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u, cell))

        def fn(p, q, u, c):
            out = multipole_reciprocal(p, q, u, c, 0.6, 2.5)
            return out.energy.sum(), out.potential, out.field

        assert torch.autograd.gradgradcheck(fn, inputs, eps=1e-6, atol=1e-6)


# ====================================================================
class TestSlab:
    def slab(self, charge=0.0, seed=0, length=40.0):
        pos, q, u, _ = random_multipoles(
            n=6,
            seed=seed,
            charge=charge,
            cell=((6.0, 0, 0), (1.0, 6.5, 0), (0, 0, 3.0)),
        )
        cell = torch.tensor(((6.0, 0, 0), (1.0, 6.5, 0), (0, 0, length)), dtype=DT)
        return pos, q, u, cell

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_charges_alone_give_the_charge_term(self, charge):
        pos, q, u, cell = self.slab(charge)
        expected = slab_correction_per_atom(pos, q, cell, 2)
        for dipoles in (None, torch.zeros_like(u)):
            got = multipole_slab_correction(pos, q, dipoles, cell, 2)
            assert torch.allclose(got.energy, expected, rtol=0, atol=1e-14)

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_potential_and_field_are_derivatives_of_the_energy(self, charge):
        pos, q, u, cell = self.slab(charge)
        out = multipole_slab_correction(pos, q, u, cell, 2)
        gq, gu = derivatives(
            lambda q, u: multipole_slab_correction(pos, q, u, cell, 2), q, u
        )
        assert torch.allclose(out.potential, gq, rtol=0, atol=1e-13)
        assert torch.allclose(out.field, -gu, rtol=0, atol=1e-13)

    @pytest.mark.parametrize("charge", [0.0, 0.9])
    def test_dipoles_are_charge_pairs_exactly(self, charge):
        """M_n and the second moment of a charge pair are exactly those of its
        dipole, so the charge-only correction of the pairs is the same number."""
        pos, q, u, cell = self.slab(charge)
        sites, charges = dipoles_as_charge_pairs(pos, q, u, 0.05)
        expected = slab_correction_per_atom(sites, charges, cell, 2).sum()
        got = multipole_slab_correction(pos, q, u, cell, 2).energy.sum()
        assert torch.allclose(got, expected, rtol=1e-12, atol=1e-13)

    def test_a_dipolar_film_does_not_feel_the_vacuum(self):
        """recip + slab correction of a neutral film with dipoles is the 2D
        sum: independent of the box length along the normal."""
        results = []
        for length in (30.0, 45.0, 60.0):
            pos, q, u, cell = self.slab(length=length)
            k_cutoff = k_cutoff_from_accuracy(0.5, 1e-13)
            recip = multipole_reciprocal(pos, q, u, cell, 0.5, k_cutoff)
            slab = multipole_slab_correction(pos, q, u, cell, 2)
            results.append(
                (recip.energy.sum() + slab.energy.sum(), recip.field + slab.field)
            )
        for energy, field in results[1:]:
            assert abs(float(energy - results[0][0])) < 1e-9
            assert (field - results[0][1]).abs().max() < 1e-9
        pos, q, u, cell = self.slab(length=30.0)
        bare = multipole_reciprocal(pos, q, u, cell, 0.5, 6.0).energy.sum()
        assert abs(float(bare - results[0][0])) > 1e-3  # the correction matters


# ====================================================================
class TestIsolated:
    def test_charges_alone_give_the_charge_term(self):
        pos, q, u, _ = random_multipoles()
        expected = isolated_erf_energy_per_atom(pos, q, 0.5)
        got = isolated_multipole(pos, q, None, 0.5)
        assert torch.allclose(got.energy, expected, rtol=0, atol=1e-14)

    def test_matches_the_pair_formula_one_pair_at_a_time(self):
        a = random_multipoles(n=4, seed=1, cell=((5.0, 0, 0), (0, 5.0, 0), (0, 0, 5.0)))
        b = random_multipoles(n=3, seed=2, cell=((4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0)))
        pos = torch.cat([a[0], b[0]])
        q = torch.cat([a[1], b[1]])
        u = torch.cat([a[2], b[2]])
        batch = torch.tensor([0] * 4 + [1] * 3)
        out = isolated_multipole(pos, q, u, 0.7, batch=batch)
        energy, potential, field = pair_loop_isolated(pos, q, u, 0.7, batch=batch)
        assert torch.allclose(out.energy, torch.tensor(energy, dtype=DT), atol=1e-13)
        assert torch.allclose(
            out.potential, torch.tensor(potential, dtype=DT), atol=1e-13
        )
        assert torch.allclose(out.field, torch.tensor(field, dtype=DT), atol=1e-13)

    def test_potential_and_field_are_derivatives_of_the_energy(self):
        pos, q, u, _ = random_multipoles(cell=((4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0)))
        out = isolated_multipole(pos, q, u, 0.7)
        gq, gu = derivatives(lambda q, u: isolated_multipole(pos, q, u, 0.7), q, u)
        assert torch.allclose(out.potential, gq, rtol=0, atol=1e-13)
        assert torch.allclose(out.field, -gu, rtol=0, atol=1e-13)

    def test_dipoles_are_the_limit_of_charge_pairs(self):
        pos, q, u, _ = random_multipoles(cell=((4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0)))
        alpha = 0.6
        multi = isolated_multipole(pos, q, u, alpha).energy.sum()
        errors = []
        for d in (2e-3, 1e-3):
            sites, charges = dipoles_as_charge_pairs(pos, q, u, d)
            pairs = isolated_erf_energy_per_atom(sites, charges, alpha).sum()
            # take out each pair's own smooth attraction, which a point dipole lacks
            inner = (u.norm(dim=1) / d) ** 2 * erf_pair_kernels(
                torch.full((len(q),), d * d, dtype=DT), alpha
            )[0]
            errors.append(float((pairs + inner.sum() - multi).abs()))
        assert errors[1] < 1e-6
        assert 3.0 < errors[0] / errors[1] < 5.0

    def test_a_cluster_in_a_growing_box_converges_onto_it(self):
        """For a neutral cluster in a cube, recip − self = isolated − 2πM²/(3V)
        + O(L⁻⁵): the tinfoil surface term, then nothing until the
        quadrupole images. Fields likewise, with +(4π/3V) M."""
        pos, q, u, _ = random_multipoles(cell=((4.0, 0, 0), (0, 4.0, 0), (0, 0, 4.0)))
        alpha = 0.5
        iso = isolated_multipole(pos, q, u, alpha)
        moment = (q[:, None] * pos + u).sum(0)
        errors = []
        for length in (24.0, 48.0):
            cell = torch.eye(3, dtype=DT) * length
            volume = length**3
            k_cutoff = k_cutoff_from_accuracy(alpha, 1e-12)
            per = multipole_reciprocal(pos, q, u, cell, alpha, k_cutoff)
            energy = per.energy.sum() + 2 * math.pi * (moment @ moment) / (3 * volume)
            field = per.field - 4 * math.pi * moment / (3 * volume)
            dphi = per.potential - per.potential[0]
            dphi_iso = iso.potential - iso.potential[0]
            tinfoil_phi = -4 * math.pi * (pos - pos[0]) @ moment / (3 * volume)
            errors.append(
                (
                    float((energy - iso.energy.sum()).abs()),
                    float((field - iso.field).abs().max()),
                    float((dphi - tinfoil_phi - dphi_iso).abs().max()),
                )
            )
        # measured: 5.8e-5 -> 1.8e-6 for the energy, a ratio of 33 = 2^5
        for coarse, fine in zip(errors[0], errors[1], strict=True):
            assert fine < 1e-5
            assert 24.0 < coarse / fine < 40.0

    def test_coincident_atoms_stay_finite_to_second_order(self):
        pos, q, u, _ = random_multipoles(
            n=3, cell=((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0))
        )
        pos = pos.clone()
        pos[1] = pos[0] + 1e-9
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u))
        out = isolated_multipole(*inputs, 0.7)
        assert out.field_gradient is None  # no quadrupoles
        assert all(bool(torch.isfinite(t).all()) for t in out[:3])
        (forces,) = torch.autograd.grad(out.energy.sum(), inputs[0], create_graph=True)
        (curv,) = torch.autograd.grad(forces.sum(), inputs[0])
        assert bool(torch.isfinite(forces).all()) and bool(torch.isfinite(curv).all())

    def test_second_derivatives(self):
        pos, q, u, _ = random_multipoles(
            n=4, cell=((3.0, 0, 0), (0, 3.0, 0), (0, 0, 3.0))
        )
        inputs = tuple(t.clone().requires_grad_(True) for t in (pos, q, u))

        def fn(p, q, u):
            out = isolated_multipole(p, q, u, 0.7)
            return out.energy.sum(), out.potential, out.field

        assert torch.autograd.gradgradcheck(fn, inputs, eps=1e-6, atol=1e-6)

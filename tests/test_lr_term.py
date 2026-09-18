"""Phase 1: the long-range (reciprocal-space) term in MACE's batch layout.

`tests/test_pme_physics.py` validates the nvalchemiops engine itself. This
file validates *our wrapper*: that it computes the reciprocal half of the Ewald
decomposition (self term and background subtracted) in eV, dispatches per graph
on `pbc`, refuses the boundary conditions Ewald is invalid under, and carries
first and second derivatives to positions, charges and cell.

Gate numbers (T1.x) refer to PLAN.md, Phase 1. Tight gradient gates use
``method="reference"`` and ``"ewald"``, whose energy and gradient are exactly
consistent; PME gets looser gates because nvalchemiops culls B-spline stencil
weights below 1e-8 in the energy but not in the gradient path
(docs/conventions.md).
"""

from __future__ import annotations

import itertools
import math
import time

import numpy as np
import pytest
import torch

import mace_lr.lr.term as term_module
from mace_lr.lr import (
    MAX_SPLINE_ORDER,
    IsolatedLongRangeEnergy,
    LongRangeEnergy,
    build_long_range_energy,
    classify_pbc,
)
from mace_lr.lr.reference import realspace_erfc_energy, reciprocal_reference
from mace_lr.units import COULOMB_CONSTANT_EV_A as KE

DT = torch.float64
MADELUNG_NACL = 1.7475645946331821
FINE_MESH = (32, 32, 32)
TIGHT = {"method": "ewald", "accuracy": 1e-8}
REFERENCE = {"method": "reference", "accuracy": 1e-10}
PME = {"method": "pme", "mesh_dimensions": FINE_MESH}


# ----------------------------------------------------------------- systems
def random_neutral(n=16, box=12.0, seed=0, device="cpu", charge=0.0):
    rng = np.random.default_rng(seed)
    pos = torch.tensor(rng.uniform(0.0, box, size=(n, 3)), dtype=DT, device=device)
    q = rng.normal(size=n)
    q = q - q.mean() + charge / n
    cell = torch.eye(3, dtype=DT, device=device) * box
    return pos, torch.tensor(q, dtype=DT, device=device), cell


def nacl(reps=2, a=2.0, device="cpu"):
    """Rocksalt lattice with nearest-neighbour distance a / 2 and alternating unit charges."""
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


def triclinic(n=6, seed=0, device="cpu"):
    rng = np.random.default_rng(seed)
    cell = torch.tensor(
        [[10.0, 0.0, 0.0], [1.5, 9.0, 0.0], [0.8, -1.2, 11.0]], dtype=DT, device=device
    )
    frac = torch.tensor(rng.uniform(0.0, 1.0, size=(n, 3)), dtype=DT, device=device)
    q = rng.normal(size=n)
    q = q - q.mean()
    return frac @ cell, torch.tensor(q, dtype=DT, device=device), cell


def concat(*systems):
    """Concatenate (pos, q, cell) systems into MACE's flat layout with pbc TTT."""
    pos = torch.cat([s[0] for s in systems])
    q = torch.cat([s[1] for s in systems])
    cell = torch.stack([s[2] for s in systems])
    batch = torch.cat(
        [
            torch.full((s[0].shape[0],), g, dtype=torch.long, device=pos.device)
            for g, s in enumerate(systems)
        ]
    )
    pbc = torch.ones((len(systems), 3), dtype=torch.bool, device=pos.device)
    return pos, q, cell, batch, pbc


def total(term, pos, q, cell, **kw):
    return term(pos, q, cell, **kw).sum()


# ==================================================================== T1.1/T1.2
class TestMatchesTheEwaldFormula:
    """The specification: reproduce recip - self - background, in eV."""

    @pytest.mark.parametrize("alpha", [0.3, 0.4, 0.6])
    @pytest.mark.parametrize(
        "kwargs,tol",
        [(PME, 1e-4), (TIGHT, 1e-8), (REFERENCE, 1e-8)],
        ids=["pme", "ewald", "reference"],
    )
    def test_matches_the_reciprocal_formula(self, device, alpha, kwargs, tol):
        pos, q, cell = random_neutral(device=device)
        ours = float(total(LongRangeEnergy(alpha=alpha, **kwargs), pos, q, cell))
        reference = reciprocal_reference(pos, q, cell, alpha)
        assert abs(ours - reference) <= tol * abs(reference)

    def test_the_self_term_is_subtracted_not_added(self, device):
        """T1.2: the sign of the self term, pinned explicitly (a silent error otherwise)."""
        pos, q, cell = random_neutral(device=device)
        alpha = 0.4
        ours = float(total(LongRangeEnergy(alpha=alpha, **TIGHT), pos, q, cell))
        self_term = alpha / math.sqrt(math.pi) * float((q**2).sum()) * KE
        reference = reciprocal_reference(pos, q, cell, alpha)
        assert abs(ours - reference) <= 1e-8 * abs(reference)
        assert abs((ours + self_term) - reference) > 0.1 * abs(reference)

    @pytest.mark.parametrize(
        "kwargs,tol", [(PME, 1e-4), (TIGHT, 1e-8)], ids=["pme", "ewald"]
    )
    def test_matches_for_an_ionic_lattice(self, device, kwargs, tol):
        """alpha = 1.0: where the k-space part of a 2 A-period lattice carries weight."""
        pos, q, cell = nacl(reps=3, device=device)
        ours = float(total(LongRangeEnergy(alpha=1.0, **kwargs), pos, q, cell))
        reference = reciprocal_reference(pos, q, cell, 1.0)
        assert abs(reference) > 1.0, "reference is ~0; the test would be vacuous"
        assert abs(ours - reference) <= tol * abs(reference)

    def test_alpha_changes_the_split(self, device):
        pos, q, cell = random_neutral(device=device)
        a = float(total(LongRangeEnergy(alpha=0.3, **TIGHT), pos, q, cell))
        b = float(total(LongRangeEnergy(alpha=0.6, **TIGHT), pos, q, cell))
        assert abs(a - b) > 0.1 * abs(a)

    def test_excludes_the_real_space_part(self, device):
        """The reciprocal sum alone must NOT equal the full Coulomb energy."""
        pos, q, cell = nacl(reps=3, a=2.0, device=device)
        ours = float(total(LongRangeEnergy(alpha=0.5, **PME), pos, q, cell))
        full_coulomb = -MADELUNG_NACL * (pos.shape[0] / 2) * KE / 1.0
        assert abs(ours - full_coulomb) > 0.1 * abs(full_coulomb)


# ==================================================================== T1.3
class TestMadelungSplit:
    """real (erfc) + reciprocal (recip - self) = the full Coulomb energy of rocksalt.

    This verifies the erfc/erf partition itself, not just the reciprocal term:
    a wrong alpha convention, a wrong constant or a missing self term would all
    break the sum even if each half looked plausible.
    """

    @pytest.mark.parametrize(
        "kwargs,tol", [(PME, 1e-5), (REFERENCE, 1e-8)], ids=["pme", "reference"]
    )
    def test_real_plus_reciprocal_gives_the_madelung_constant(
        self, device, kwargs, tol
    ):
        alpha, a = 0.5, 2.0
        pos, q, cell = nacl(reps=2, a=a, device=device)  # L = 4 A, d = 1 A
        lr = total(LongRangeEnergy(alpha=alpha, **kwargs), pos, q, cell)
        real = KE * realspace_erfc_energy(pos, q, cell, alpha, r_cutoff=12.0)
        madelung = -float(lr + real) * (2.0 / pos.shape[0]) * (a / 2) / KE
        assert abs(madelung - MADELUNG_NACL) <= tol * MADELUNG_NACL


# ==================================================================== T1.4
class TestNonNeutralCells:
    """Q != 0: the neutralising background must be in, and match the formula."""

    @pytest.mark.parametrize(
        "kwargs,tol",
        [(PME, 1e-6), (TIGHT, 1e-8), (REFERENCE, 1e-8)],
        ids=["pme", "ewald", "reference"],
    )
    def test_single_ion_and_charged_cell_match_oracle_with_background(
        self, device, kwargs, tol
    ):
        alpha = 0.5
        ion = (
            torch.tensor([[1.0, 2.0, 3.0]], dtype=DT, device=device),
            torch.tensor([1.0], dtype=DT, device=device),
            torch.eye(3, dtype=DT, device=device) * 10.0,
        )
        charged = random_neutral(n=4, box=10.0, seed=2, device=device, charge=2.0)
        for pos, q, cell in (ion, charged):
            ours = float(total(LongRangeEnergy(alpha=alpha, **kwargs), pos, q, cell))
            with_bg = reciprocal_reference(pos, q, cell, alpha, background=True)
            without_bg = reciprocal_reference(pos, q, cell, alpha, background=False)
            assert abs(ours - with_bg) <= tol * abs(with_bg)
            assert abs(ours - without_bg) > 1e-2 * abs(with_bg), (
                "background term would not be discriminated"
            )


# ==================================================================== T1.5/T1.6
class TestMeshAndSpline:
    def test_pme_equals_ewald_at_a_fine_mesh(self, device):
        """T1.5a: h <= 0.4 A on 10-12.4 A cells."""
        for box in (10.0, 12.429):
            pos, q, cell = random_neutral(n=16, box=box, device=device)
            pme = float(total(LongRangeEnergy(alpha=0.4, **PME), pos, q, cell))
            ewald = float(total(LongRangeEnergy(alpha=0.4, **TIGHT), pos, q, cell))
            assert abs(pme - ewald) <= 1e-5 * abs(ewald)

    def test_default_spacing_passes_the_mesh_check(self, device):
        """T1.5b: the default mesh_spacing = min(1.0, 1/(2 alpha)) passes rel <= 1e-4."""
        for alpha, box in ((0.4, 12.429), (0.5, 10.0)):
            pos, q, cell = random_neutral(n=16, box=box, device=device)
            term = LongRangeEnergy(alpha=alpha)
            assert term.mesh_spacing == pytest.approx(min(1.0, 1.0 / (2 * alpha)))
            pme = float(total(term, pos, q, cell))
            ewald = float(total(LongRangeEnergy(alpha=alpha, **TIGHT), pos, q, cell))
            assert abs(pme - ewald) <= 1e-4 * abs(ewald)

    def test_a_coarse_mesh_is_flagged(self, device):
        """T1.5c: h = 2 / alpha fails the 1e-4 check."""
        alpha = 0.5
        pos, q, cell = random_neutral(n=16, box=12.0, device=device)
        coarse = float(
            total(LongRangeEnergy(alpha=alpha, mesh_spacing=2.0 / alpha), pos, q, cell)
        )
        ewald = float(total(LongRangeEnergy(alpha=alpha, **TIGHT), pos, q, cell))
        assert abs(coarse - ewald) > 1e-4 * abs(ewald)

    @pytest.mark.parametrize("order,tol", [(3, 5e-5), (4, 1e-5), (5, 2e-7), (6, 2e-7)])
    def test_supported_spline_orders_track_ewald(self, device, order, tol):
        """T1.6: orders 3-6 converge as expected at 32^3, alpha 0.5, L 10."""
        pos, q, cell = random_neutral(n=16, box=10.0, device=device)
        pme = float(
            total(
                LongRangeEnergy(
                    alpha=0.5, mesh_dimensions=FINE_MESH, spline_order=order
                ),
                pos,
                q,
                cell,
            )
        )
        ewald = float(total(LongRangeEnergy(alpha=0.5, **TIGHT), pos, q, cell))
        assert abs(pme - ewald) <= tol * abs(ewald)

    @pytest.mark.parametrize("order", [7, 8, 10])
    def test_rejects_unsupported_spline_order(self, order):
        with pytest.raises(ValueError, match="silently dropped"):
            LongRangeEnergy(spline_order=order)

    def test_rejects_too_low_spline_order(self):
        with pytest.raises(ValueError, match="at least 3"):
            LongRangeEnergy(spline_order=2)

    def test_default_order_is_within_supported_range(self):
        assert LongRangeEnergy().spline_order <= MAX_SPLINE_ORDER


# ==================================================================== T1.7/T1.8
def _per_atom(term, cell_grad):
    def fn(pos, q, cell):
        return term(pos, q, cell if cell_grad else cell.detach())

    return fn


class TestGradients:
    @pytest.mark.parametrize(
        "kwargs,second_atol", [(REFERENCE, 1e-5), (PME, 1e-3)], ids=["reference", "pme"]
    )
    def test_gradcheck_per_atom_energy(self, device, nondet_tol, kwargs, second_atol):
        """T1.7: first derivatives w.r.t. positions, charges and a triclinic cell, and
        second derivatives w.r.t. positions and charges, on the per-atom output.

        PME's mixed second derivatives contracted with arbitrary per-atom cotangents
        are accurate only to ~1e-4 absolute in nvalchemiops 0.4.1 (the charge-gradient
        double backward), so PME gets atol 1e-3 and a fixed seed for the random
        cotangents; the training directions -- d/dq of the force and of the strain
        gradient -- are verified exact by finite differences in T1.8 and T1.9.
        """
        pos, q, cell = triclinic(device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        inputs = (
            pos.clone().requires_grad_(True),
            q.clone().requires_grad_(True),
            cell.clone().requires_grad_(True),
        )
        fn = lambda p, c, ce: term(p, c, ce)  # noqa: E731
        assert torch.autograd.gradcheck(
            fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=nondet_tol
        )
        fixed_cell = lambda p, c: term(p, c, cell)  # noqa: E731
        torch.manual_seed(0)
        assert torch.autograd.gradgradcheck(
            fixed_cell,
            inputs[:2],
            eps=1e-6,
            atol=second_atol,
            rtol=1e-3,
            nondet_tol=nondet_tol,
        )

    def test_gradgradcheck_reference_including_the_cell(self, device, nondet_tol):
        """The pure-torch reference is exactly twice differentiable in the cell as well."""
        pos, q, cell = triclinic(device=device)
        term = LongRangeEnergy(alpha=0.5, **REFERENCE)
        inputs = (
            pos.clone().requires_grad_(True),
            q.clone().requires_grad_(True),
            cell.clone().requires_grad_(True),
        )
        fn = lambda p, c, ce: term(p, c, ce)  # noqa: E731
        assert torch.autograd.gradgradcheck(
            fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=nondet_tol
        )

    def test_pme_charge_gradient_cell_derivative_is_slightly_inexact_upstream(
        self, device
    ):
        """nvalchemiops 0.4.1: with a cell that requires grad, d/d(cell) of the PME
        *charge gradient* dE/dq is ~3e-5 relative off its finite difference. The
        training directions -- d/dq of the position gradient (forces) and of the strain
        gradient (stress) -- are exact to 1e-10 (TestStress, T1.8). Pinned in a band so
        an upstream fix is noticed and this note can be dropped."""
        pos, q0, cell0 = triclinic(device=device)
        term = LongRangeEnergy(alpha=0.5, **PME)

        def charge_gradient(cell):
            q = q0.clone().requires_grad_(True)
            (g,) = torch.autograd.grad(term(pos, q, cell).sum(), q, create_graph=True)
            return g

        cell = cell0.clone().requires_grad_(True)
        g = charge_gradient(cell)
        analytic = torch.stack(
            [
                torch.autograd.grad(g[k], cell, retain_graph=True)[0]
                for k in range(q0.numel())
            ]
        )
        h = 1e-5
        numeric = torch.zeros_like(analytic)
        for a in range(3):
            for b in range(3):
                plus, minus = cell0.clone(), cell0.clone()
                plus[a, b] += h
                minus[a, b] -= h
                numeric[:, a, b] = (
                    charge_gradient(plus).detach() - charge_gradient(minus).detach()
                ) / (2 * h)
        rel = float((analytic - numeric).abs().max() / numeric.abs().max())
        assert 1e-8 <= rel <= 1e-3, rel

    def test_gradcheck_ewald_per_system(self, device, nondet_tol):
        """T1.7: Ewald on the per-system sum (k-vectors regenerated inside)."""
        pos, q, cell = triclinic(device=device)
        term = LongRangeEnergy(alpha=0.5, **TIGHT)
        inputs = (
            pos.clone().requires_grad_(True),
            q.clone().requires_grad_(True),
            cell.clone().requires_grad_(True),
        )
        fn = lambda p, c, ce: term(p, c, ce).sum()  # noqa: E731
        assert torch.autograd.gradcheck(
            fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=nondet_tol
        )
        assert torch.autograd.gradgradcheck(
            fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=nondet_tol
        )

    @pytest.mark.xfail(
        strict=True,
        reason="nvalchemiops 0.4.1: ewald_reciprocal_space double backward is wrong for a "
        "non-uniform per-atom cotangent (MACE's per-system path is exact). Pinned so an "
        "upstream fix is noticed.",
    )
    def test_gradgradcheck_ewald_per_atom_is_wrong_upstream(self, device, nondet_tol):
        pos, q, cell = triclinic(device=device)
        term = LongRangeEnergy(alpha=0.5, **TIGHT)
        inputs = (pos.clone().requires_grad_(True), q.clone().requires_grad_(True))
        fn = lambda p, c: term(p, c, cell)  # noqa: E731
        assert torch.autograd.gradgradcheck(
            fn, inputs, eps=1e-6, atol=1e-5, rtol=1e-3, nondet_tol=nondet_tol
        )

    @staticmethod
    def _toy_head(R, W, batch, num_graphs):
        """q = proj(tanh(R W)): position-dependent charges, neutral per graph."""
        raw = torch.tanh(R @ W)
        counts = torch.zeros(num_graphs, dtype=raw.dtype, device=raw.device).index_add(
            0, batch, torch.ones_like(raw)
        )
        mean = (
            torch.zeros(num_graphs, dtype=raw.dtype, device=raw.device).index_add(
                0, batch, raw
            )
            / counts
        )
        return raw - mean[batch]

    @pytest.mark.parametrize(
        "kwargs,tol_vs_ref",
        [
            (REFERENCE, None),
            (TIGHT, 1e-8),
            ({"method": "pme", "mesh_dimensions": (10, 10, 10)}, 5e-3),
            (PME, 1e-5),
        ],
        ids=["reference", "ewald", "pme10", "pme32"],
    )
    def test_force_loss_double_backward_matches_finite_differences(
        self, device, kwargs, tol_vs_ref
    ):
        """T1.8: the training path energy -> force -> loss -> d/dtheta, checked by FD in theta.

        Every method is self-consistent to 1e-6 (the analytic d/dtheta matches FD of
        its own force loss). Against the exact reference, PME at 32^3 agrees to 1e-5;
        at a 10^3 mesh on 10-11 A cells (h ~ 1/(2 alpha), the coarsest allowed) the
        force-loss gradient carries ~1e-3 relative discretisation error (measured
        1.1e-3) -- fine for training, and the reason the mesh check exists.
        """
        s0 = random_neutral(n=12, box=10.0, seed=0, device=device)
        s1 = random_neutral(n=10, box=11.0, seed=1, device=device)
        pos, _, cell, batch, pbc = concat(s0, s1)
        weights = torch.tensor([1.0, 0.5], dtype=DT, device=device)
        W0 = torch.tensor([0.3, -0.2, 0.15], dtype=DT, device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)

        def loss_fn(W, create_graph):
            R = pos.clone().requires_grad_(True)
            q = self._toy_head(R, W, batch, 2)
            energy = term(R, q, cell, batch, pbc).sum()
            (grad,) = torch.autograd.grad(energy, R, create_graph=True)
            force = -grad
            return (weights[batch] * (force * force).sum(dim=1)).sum()

        W = W0.clone().requires_grad_(True)
        (analytic,) = torch.autograd.grad(loss_fn(W, True), W)
        h = 1e-5
        numeric = torch.zeros(3, dtype=DT, device=device)
        for k in range(3):
            e = torch.zeros(3, dtype=DT, device=device)
            e[k] = h
            numeric[k] = (
                loss_fn(W0 + e, False).detach() - loss_fn(W0 - e, False).detach()
            ) / (2 * h)
        assert (analytic - numeric).abs().max() <= 1e-6 * analytic.abs().max()
        if tol_vs_ref is not None:
            ref_term = LongRangeEnergy(alpha=0.5, **REFERENCE)
            Wr = W0.clone().requires_grad_(True)
            R = pos.clone().requires_grad_(True)
            q = self._toy_head(R, Wr, batch, 2)
            (grad,) = torch.autograd.grad(
                ref_term(R, q, cell, batch, pbc).sum(), R, create_graph=True
            )
            (ref_analytic,) = torch.autograd.grad(
                (weights[batch] * (grad * grad).sum(dim=1)).sum(), Wr
            )
            assert (
                analytic - ref_analytic
            ).abs().max() <= tol_vs_ref * ref_analytic.abs().max()

    def test_detached_charges_change_the_force(self, device):
        """T1.8 negative control: the charge-response term is really in the force."""
        pos, _, cell = random_neutral(n=16, box=10.0, device=device)
        W = torch.tensor([0.3, -0.2, 0.15], dtype=DT, device=device)
        term = LongRangeEnergy(alpha=0.5, **REFERENCE)
        R = pos.clone().requires_grad_(True)
        q = self._toy_head(R, W, torch.zeros(16, dtype=torch.long, device=device), 1)
        attached = -torch.autograd.grad(term(R, q, cell).sum(), R)[0]
        R2 = pos.clone().requires_grad_(True)
        detached = -torch.autograd.grad(term(R2, q.detach(), cell).sum(), R2)[0]
        assert (attached - detached).abs().max() > 0.1


# ==================================================================== T1.9
def _strain(term, pos, q, cell, batch=None, pbc=None):
    """Return the analytic virial -dE/dD and the FD one, D a symmetric displacement."""
    num_graphs = cell.reshape(-1, 3, 3).shape[0]
    b = (
        torch.zeros(pos.shape[0], dtype=torch.long, device=pos.device)
        if batch is None
        else batch
    )
    cell3 = cell.reshape(-1, 3, 3)

    def energy(D):
        sym = 0.5 * (D + D.transpose(-1, -2))
        p = pos + torch.einsum("be,bec->bc", pos, sym[b])
        c = cell3 + cell3 @ sym
        return term(p, q, c, b, pbc).sum()

    D = torch.zeros((num_graphs, 3, 3), dtype=DT, device=pos.device, requires_grad=True)
    (analytic,) = torch.autograd.grad(energy(D), D)
    h = 1e-5
    numeric = torch.zeros_like(analytic)
    for g in range(num_graphs):
        for a in range(3):
            for c in range(3):
                plus = torch.zeros_like(analytic)
                plus[g, a, c] = h
                numeric[g, a, c] = (energy(plus).detach() - energy(-plus).detach()) / (
                    2 * h
                )
    return -analytic, -numeric


class TestStress:
    @pytest.mark.parametrize(
        "kwargs,atol",
        [(REFERENCE, 1e-7), (TIGHT, 1e-7), (PME, 1e-5)],
        ids=["reference", "ewald", "pme"],
    )
    def test_virial_matches_finite_difference_strain(self, device, kwargs, atol):
        """T1.9: all nine signed components of -dE/dD against central differences."""
        pos, q, cell = triclinic(n=8, device=device)
        analytic, numeric = _strain(LongRangeEnergy(alpha=0.5, **kwargs), pos, q, cell)
        assert analytic.abs().max() > 1e-3, "virial ~0; the test would be vacuous"
        assert (analytic - numeric).abs().max() <= atol

    def test_pme_virial_residual_is_bounded_and_present(self, device):
        """T1.9 consistency pin: the PME energy/gradient culling shows up in the strain
        derivative at the 1e-8..1e-4 eV level. Fails if nvalchemiops fixes it, so
        the gates can then be tightened deliberately."""
        pos, q, cell = triclinic(n=8, device=device)
        analytic, numeric = _strain(LongRangeEnergy(alpha=0.5, **PME), pos, q, cell)
        residual = float((analytic - numeric).abs().max())
        assert 1e-8 <= residual <= 1e-4, residual

    def test_detached_k_vectors_break_the_ewald_virial(self, device, monkeypatch):
        """Reciprocal vectors must deform with the cell (deepmd-lr's lesson)."""
        original = term_module.generate_k_vectors_ewald_summation
        monkeypatch.setattr(
            term_module,
            "generate_k_vectors_ewald_summation",
            lambda cell, kc: original(cell, kc).detach(),
        )
        pos, q, cell = triclinic(n=8, device=device)
        analytic, numeric = _strain(LongRangeEnergy(alpha=0.5, **TIGHT), pos, q, cell)
        assert (analytic - numeric).abs().max() > 1e-3

    @pytest.mark.parametrize(
        "kwargs,tol",
        [(REFERENCE, 1e-6), (TIGHT, 1e-6), (PME, 1e-8)],
        ids=["reference", "ewald", "pme"],
    )
    def test_stress_loss_double_backward_to_charges(self, device, kwargs, tol):
        """T1.9: d(sum virial^2)/dq matches finite differences in q -- the stress-training
        direction, exact for PME too (measured 3e-10) although the cell requires grad."""
        pos, q0, cell = triclinic(n=8, device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)

        def loss(q):
            D = torch.zeros((1, 3, 3), dtype=DT, device=device, requires_grad=True)
            sym = 0.5 * (D + D.transpose(-1, -2))
            energy = term(pos + pos @ sym[0], q, cell + cell @ sym[0]).sum()
            (g,) = torch.autograd.grad(energy, D, create_graph=True)
            return (g * g).sum()

        q = q0.clone().requires_grad_(True)
        (analytic,) = torch.autograd.grad(loss(q), q)
        h = 1e-5
        numeric = torch.zeros_like(q0)
        for i in range(q0.numel()):
            e = torch.zeros_like(q0)
            e[i] = h
            numeric[i] = (loss(q0 + e).detach() - loss(q0 - e).detach()) / (2 * h)
        assert (analytic - numeric).abs().max() <= tol * analytic.abs().max()


# ==================================================================== T1.10
class TestBatching:
    @pytest.mark.parametrize(
        "kwargs,tol",
        [(PME, 1e-12), (TIGHT, None), (REFERENCE, 1e-12)],
        ids=["pme", "ewald", "reference"],
    )
    def test_batched_equals_single(self, device, kwargs, tol):
        """T1.10: three graphs with different cells; PME/reference exact, Ewald to 1e-7 rel
        (nvalchemiops shares the Miller bounds over the batch)."""
        systems = [
            random_neutral(n=n, box=b, seed=s, device=device)
            for n, b, s in ((16, 10.0, 0), (12, 11.3, 1), (10, 12.0, 2))
        ]
        systems.append(triclinic(n=6, seed=3, device=device))
        pos, q, cell, batch, pbc = concat(*systems)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        batched = term(pos, q, cell, batch, pbc)
        start = 0
        for s in systems:
            n = s[0].shape[0]
            single = term(s[0], s[1], s[2])
            diff = float((batched[start : start + n] - single).abs().max())
            if tol is None:
                assert diff <= 1e-7 * float(single.abs().sum())
            else:
                assert diff <= tol
            start += n

    def test_flat_cell_layout_is_accepted(self, device):
        """MACE batches cell as (3B, 3)."""
        systems = [
            random_neutral(seed=0, device=device),
            random_neutral(seed=1, box=11.0, device=device),
        ]
        pos, q, cell, batch, pbc = concat(*systems)
        term = LongRangeEnergy(alpha=0.5, **REFERENCE)
        assert torch.allclose(
            term(pos, q, cell.reshape(-1, 3), batch, pbc),
            term(pos, q, cell, batch, pbc),
        )

    def test_int64_batch_is_accepted_and_shuffled_batch_raises(self, device):
        systems = [
            random_neutral(seed=0, device=device),
            random_neutral(seed=1, device=device),
        ]
        pos, q, cell, batch, pbc = concat(*systems)
        term = LongRangeEnergy(alpha=0.5, **PME)
        assert batch.dtype == torch.int64
        term(pos, q, cell, batch, pbc)
        perm = torch.randperm(pos.shape[0], device=device)
        with pytest.raises(ValueError, match="grouped by graph"):
            term(pos[perm], q[perm], cell, batch[perm], pbc)

    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_graph_mask_disables_a_graph_exactly(self, device, kwargs):
        systems = [
            random_neutral(seed=0, device=device),
            random_neutral(seed=1, box=11.0, device=device),
            random_neutral(seed=2, device=device),
        ]
        pos, q, cell, batch, pbc = concat(*systems)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        full = term(pos, q, cell, batch, pbc)
        mask = torch.tensor([True, False, True], device=device)
        masked = term(pos, q, cell, batch, pbc, graph_mask=mask)
        assert float(masked[batch == 1].abs().max()) == 0.0
        assert float((masked[batch != 1] - full[batch != 1]).abs().max()) <= 1e-12
        # and no gradient reaches the masked graph's charges
        qg = q.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(
            term(pos, qg, cell, batch, pbc, graph_mask=mask).sum(), qg
        )
        assert float(grad[batch == 1].abs().max()) == 0.0

    def test_identical_graphs_give_identical_energies(self, device):
        pos, q, cell = nacl(reps=2, device=device)
        systems = [(pos, q, cell)] * 3
        p, c, cl, batch, pbc = concat(*systems)
        energy = LongRangeEnergy(alpha=0.5, **PME)(p, c, cl, batch, pbc)
        totals = torch.stack([energy[batch == g].sum() for g in range(3)])
        assert torch.allclose(totals, totals[0].expand(3), atol=1e-9)


# ==================================================================== T1.11
class TestInvariances:
    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_zero_charges_give_exactly_zero(self, device, kwargs):
        pos, q, cell = random_neutral(device=device)
        energy = LongRangeEnergy(alpha=0.5, **kwargs)(pos, torch.zeros_like(q), cell)
        assert float(energy.abs().max()) == 0.0

    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_global_charge_inversion(self, device, kwargs):
        """The global sign of the charges is unobservable: E is bilinear in q."""
        pos, q, cell = random_neutral(device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        assert float((term(pos, q, cell) - term(pos, -q, cell)).abs().max()) <= 1e-12

    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_lattice_vector_translation(self, device, kwargs):
        pos, q, cell = triclinic(n=8, device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        base = term(pos, q, cell).sum()
        shifted = term(pos + cell[0] - cell[2], q, cell).sum()
        assert abs(float(base - shifted)) <= 1e-12 * max(1.0, abs(float(base)))

    @pytest.mark.parametrize(
        "kwargs,tol",
        [(TIGHT, 1e-12), (REFERENCE, 1e-12), ({"method": "pme"}, 1e-4)],
        ids=["ewald", "reference", "pme-default-mesh"],
    )
    def test_generic_translation(self, device, kwargs, tol):
        """Exact for the explicit sums; PME is translation-variant at the mesh discretisation level."""
        pos, q, cell = random_neutral(device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        base = term(pos, q, cell).sum()
        shifted = term(
            pos + torch.tensor([0.37, -1.21, 2.9], dtype=DT, device=device), q, cell
        ).sum()
        assert abs(float(base - shifted)) <= tol * abs(float(base))


# ==================================================================== T1.13
class TestMeshChoice:
    """A spacing-derived mesh is a step function of the cell (deepmd-lr's TestMeshChoice)."""

    @staticmethod
    def _scaling_derivative(term, pos, q, cell, eps):
        hi = float(term(pos * (1 + eps), q, cell * (1 + eps)).sum())
        lo = float(term(pos * (1 - eps), q, cell * (1 - eps)).sum())
        return (hi - lo) / (2 * eps)

    def test_spacing_derived_mesh_jumps_at_a_boundary(self, device):
        pos, q, cell = random_neutral(n=32, box=12.0, device=device)
        term = LongRangeEnergy(alpha=0.5, mesh_spacing=1.0)  # 12.0 / 1.0 == 12 exactly
        coarse = self._scaling_derivative(term, pos, q, cell, 1e-4)
        fine = self._scaling_derivative(term, pos, q, cell, 1e-6)
        assert abs(coarse) > 1e-3, "derivative is ~0; the test would be vacuous"
        assert abs(fine - coarse) > 0.1 * abs(coarse)

    def test_fixed_mesh_is_smooth_across_that_boundary(self, device):
        pos, q, cell = random_neutral(n=32, box=12.0, device=device)
        term = LongRangeEnergy(alpha=0.5, mesh_dimensions=(12, 12, 12))
        coarse = self._scaling_derivative(term, pos, q, cell, 1e-4)
        fine = self._scaling_derivative(term, pos, q, cell, 1e-6)
        assert abs(coarse) > 1e-3
        assert abs(fine - coarse) < 1e-3 * abs(coarse)


# ==================================================================== T1.14
class TestTorchPME:
    """An external implementation: torch-pme's full Coulomb energy minus our
    real-space erfc sum equals our reciprocal term, with our prefactor."""

    @pytest.mark.parametrize(
        "kwargs,tol",
        [({"method": "ewald", "accuracy": 1e-10}, 1e-6), (PME, 1e-5)],
        ids=["ewald", "pme"],
    )
    def test_full_minus_real_equals_ours(self, device, kwargs, tol):
        pytest.importorskip("torchpme")
        from mace_lr.lr.reference.torchpme_ref import torchpme_full_coulomb

        alpha, r_cutoff = 0.5, 12.0
        pos, q, cell = random_neutral(n=16, box=12.0, device=device)
        p1 = pos.clone().requires_grad_(True)
        full = torchpme_full_coulomb(
            p1, q, cell, alpha, r_cutoff=r_cutoff, accuracy=1e-12, prefactor=KE
        )
        p2 = pos.clone().requires_grad_(True)
        real = KE * realspace_erfc_energy(p2, q, cell, alpha, r_cutoff=r_cutoff)
        p3 = pos.clone().requires_grad_(True)
        ours = LongRangeEnergy(alpha=alpha, **kwargs)(p3, q, cell).sum()
        assert abs(float(full - real - ours)) <= tol * abs(float(ours))
        f_full = -torch.autograd.grad(full, p1)[0]
        f_real = -torch.autograd.grad(real, p2)[0]
        f_ours = -torch.autograd.grad(ours, p3)[0]
        assert float((f_full - f_real - f_ours).abs().max()) <= 10 * tol * float(
            f_ours.abs().max()
        )


# ==================================================================== T1.15
class TestDevicesAndDtypes:
    @pytest.mark.gpu
    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_cpu_and_gpu_agree(self, kwargs):
        pos, q, cell = random_neutral()
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        cpu = term(pos, q, cell)
        gpu = term(pos.cuda(), q.cuda(), cell.cuda()).cpu()
        assert float((cpu - gpu).abs().max()) <= 1e-10

    @pytest.mark.parametrize(
        "kwargs", [PME, TIGHT, REFERENCE], ids=["pme", "ewald", "reference"]
    )
    def test_float32_tracks_float64(self, device, kwargs):
        pos, q, cell = random_neutral(device=device)
        term = LongRangeEnergy(alpha=0.5, **kwargs)
        e64 = term(pos, q, cell)
        e32 = term(pos.float(), q.float(), cell.float())
        assert e32.dtype == torch.float32
        assert abs(float(e32.sum()) - float(e64.sum())) <= 1e-4 * abs(float(e64.sum()))


# ==================================================================== T1.16
def dipolar_slab(box_z, n=64, box_xy=14.0, device="cpu", extra_charge=0.0):
    """Two oppositely charged sheets at z = 3 and 7 A: a strong dipole across z."""
    rng = np.random.default_rng(0)
    xy = rng.uniform(0.0, box_xy, size=(n, 2))
    z = np.where(np.arange(n) < n // 2, 3.0, 7.0)
    q = np.where(np.arange(n) < n // 2, 1.0, -1.0).astype(float)
    q[0] += extra_charge
    pos = torch.tensor(np.column_stack([xy, z]), dtype=DT, device=device)
    cell = torch.diag(torch.tensor([box_xy, box_xy, box_z], dtype=DT, device=device))
    pbc = torch.tensor([[True, True, False]], device=device)
    return pos, torch.tensor(q, dtype=DT, device=device), cell, pbc


class TestSlabCorrection:
    def _energy(self, box_z, device, **kwargs):
        pos, q, cell, pbc = dipolar_slab(box_z, device=device)
        term = LongRangeEnergy(alpha=0.4, mesh_spacing=0.8, **kwargs)
        return float(
            term(pos, q, cell, pbc=pbc if kwargs.get("slab_correction") else None).sum()
        )

    def test_uncorrected_slab_energy_drifts_with_vacuum(self, device):
        near, far = self._energy(40.0, device), self._energy(160.0, device)
        assert abs(far - near) > 0.05 * abs(near)

    def test_corrected_slab_energy_is_vacuum_independent(self, device):
        """T1.16: PME + Yeh-Berkowitz over L_open 40/80/160 A (14 A in-plane)."""
        energies = [
            self._energy(L, device, slab_correction=True) for L in (40.0, 80.0, 160.0)
        ]
        assert max(energies) - min(energies) <= 1e-4

    def test_correction_changes_the_answer(self, device):
        plain = self._energy(40.0, device)
        corrected = self._energy(40.0, device, slab_correction=True)
        assert abs(corrected - plain) > 0.01 * abs(plain)

    def test_thin_vacuum_is_the_documented_hazard(self, device):
        """L_vac / L_par ~ 0.7: the YB residual ~ exp(-2 pi L_vac / L_par) is visible, and warned about."""
        converged = self._energy(160.0, device, slab_correction=True)
        with pytest.warns(UserWarning, match="vacuum"):
            thin = self._energy(
                14.0, device, slab_correction=True
            )  # slab 4 A thick -> ~10 A vacuum
        assert abs(thin - converged) > 1e-3

    def test_reference_slab_correction_matches_nvalchemiops(self, device):
        """Our pure-torch Yeh-Berkowitz (Ballenegger form) against the library, neutral and charged."""
        for extra in (0.0, 1.0):
            pos, q, cell, pbc = dipolar_slab(40.0, device=device, extra_charge=extra)
            ewald = LongRangeEnergy(alpha=0.4, **TIGHT, slab_correction=True)(
                pos, q, cell, pbc=pbc
            ).sum()
            ref = LongRangeEnergy(alpha=0.4, **REFERENCE, slab_correction=True)(
                pos, q, cell, pbc=pbc
            ).sum()
            assert abs(float(ewald - ref)) <= 1e-8 * abs(float(ref))

    def test_charged_slab_is_invariant_under_a_rigid_normal_shift(self, device):
        pos, q, cell, pbc = dipolar_slab(40.0, device=device, extra_charge=1.0)
        term = LongRangeEnergy(alpha=0.4, **TIGHT, slab_correction=True)
        base = term(pos, q, cell, pbc=pbc).sum()
        shifted = term(
            pos + torch.tensor([0.0, 0.0, 5.0], dtype=DT, device=device),
            q,
            cell,
            pbc=pbc,
        ).sum()
        assert abs(float(base - shifted)) <= 1e-10 * abs(float(base))

    def test_wrapped_slab_is_unwrapped_and_an_overfilled_axis_is_refused(self, device):
        pos, q, cell, pbc = dipolar_slab(40.0, device=device, extra_charge=1.0)
        term = LongRangeEnergy(alpha=0.4, **TIGHT, slab_correction=True)
        base = term(pos, q, cell, pbc=pbc).sum()
        wrapped = pos.clone()
        wrapped[:, 2] = torch.remainder(
            wrapped[:, 2] - 5.0, 40.0
        )  # sheets at 38 and 2 A
        assert abs(float(term(wrapped, q, cell, pbc=pbc).sum() - base)) <= 1e-10 * abs(
            float(base)
        )
        # two sheets 24 A apart in a 40 A axis are a valid 16 A slab through the
        # boundary (the vacuum is the larger gap); atoms spread over 30 A are not
        thick = pos.clone()
        thick[:, 2] = torch.linspace(0.0, 30.0, pos.shape[0], dtype=DT, device=device)
        with pytest.raises(ValueError, match="contiguous"):
            term(thick, q, cell, pbc=pbc)

    def test_open_axis_length_replaces_the_inflated_row(self, device):
        """MACE inflates the open-axis row for its neighbour list; slab_open_axis_length fixes it."""
        pos, q, cell, pbc = dipolar_slab(40.0, device=device)
        inflated = cell.clone()
        inflated[2, 2] = 282.0
        term = LongRangeEnergy(alpha=0.4, **TIGHT, slab_correction=True)
        fixed = LongRangeEnergy(
            alpha=0.4, **TIGHT, slab_correction=True, slab_open_axis_length=40.0
        )
        assert (
            abs(
                float(
                    fixed(pos, q, inflated, pbc=pbc).sum()
                    - term(pos, q, cell, pbc=pbc).sum()
                )
            )
            <= 1e-10
        )
        # PME with a fixed mesh whose open axis is derived from the spacing
        pme_fixed = LongRangeEnergy(
            alpha=0.4,
            mesh_dimensions=[18, 18, None],
            mesh_spacing=0.8,
            slab_correction=True,
            slab_open_axis_length=40.0,
        )
        pme_plain = LongRangeEnergy(
            alpha=0.4, mesh_dimensions=[18, 18, 50], slab_correction=True
        )
        assert (
            abs(
                float(
                    pme_fixed(pos, q, inflated, pbc=pbc).sum()
                    - pme_plain(pos, q, cell, pbc=pbc).sum()
                )
            )
            <= 1e-10
        )

    def test_mixed_batch_matches_standalone(self, device):
        bulk = random_neutral(device=device)
        pos_s, q_s, cell_s, pbc_s = dipolar_slab(40.0, device=device)
        pos = torch.cat([bulk[0], pos_s])
        q = torch.cat([bulk[1], q_s])
        cell = torch.stack([bulk[2], cell_s])
        batch = torch.cat(
            [
                torch.zeros(16, dtype=torch.long, device=device),
                torch.ones(64, dtype=torch.long, device=device),
            ]
        )
        pbc = torch.cat([torch.ones((1, 3), dtype=torch.bool, device=device), pbc_s])
        term = LongRangeEnergy(alpha=0.4, mesh_spacing=0.8, slab_correction=True)
        energy = term(pos, q, cell, batch, pbc)
        assert abs(float(energy[:16].sum() - term(*bulk).sum())) <= 1e-10
        assert (
            abs(float(energy[16:].sum() - term(pos_s, q_s, cell_s, pbc=pbc_s).sum()))
            <= 1e-10
        )

    def test_gradients_flow_through_the_correction(self, device):
        pos, q, cell, pbc = dipolar_slab(40.0, device=device)
        term = LongRangeEnergy(alpha=0.4, mesh_spacing=0.8, slab_correction=True)
        p = pos.clone().requires_grad_(True)
        c = q.clone().requires_grad_(True)
        force = -torch.autograd.grad(
            term(p, c, cell, pbc=pbc).sum(), p, create_graph=True
        )[0]
        grad_q = torch.autograd.grad((force**2).sum(), c)[0]
        assert torch.isfinite(force).all() and torch.isfinite(grad_q).all()
        assert float(grad_q.abs().sum()) > 0.0

    def test_slab_without_the_correction_is_refused(self, device):
        pos, q, cell, pbc = dipolar_slab(40.0, device=device)
        with pytest.raises(ValueError, match="slab_correction: true"):
            LongRangeEnergy(alpha=0.4)(pos, q, cell, pbc=pbc)
        with pytest.raises(ValueError, match="slab_correction: true"):
            LongRangeEnergy(pbc=[True, True, False])
        with pytest.raises(ValueError, match="exactly one non-periodic axis"):
            LongRangeEnergy(slab_correction=True, pbc=[True, True, True])
        with pytest.raises(ValueError, match="only applies with slab_correction"):
            LongRangeEnergy(slab_open_axis_length=40.0)

    def test_explicit_pbc_setting_must_match_the_graphs(self, device):
        pos, q, cell, pbc = dipolar_slab(40.0, device=device)
        term = LongRangeEnergy(
            alpha=0.4, mesh_spacing=0.8, slab_correction=True, pbc=[True, True, False]
        )
        term(pos, q, cell, pbc=pbc)
        with pytest.raises(ValueError, match="different periodicity"):
            term(pos, q, cell, pbc=torch.ones((1, 3), dtype=torch.bool, device=device))


# ==================================================================== T1.17
class TestTiming:
    @pytest.mark.gpu
    def test_training_step_cost_of_the_term(self):
        """T1.17: 10 x 192 atoms, 10^3 mesh, E + F(create_graph) + force-loss backward < 40 ms (f64, GB10)."""
        device = "cuda"
        systems = [
            random_neutral(n=192, box=12.429, seed=s, device=device) for s in range(10)
        ]
        pos, q, cell, batch, pbc = concat(*systems)
        term = LongRangeEnergy(alpha=0.4, mesh_dimensions=(10, 10, 10))

        def step():
            p = pos.clone().requires_grad_(True)
            c = q.clone().requires_grad_(True)
            energy = term(p, c, cell, batch, pbc).sum()
            force = -torch.autograd.grad(energy, p, create_graph=True)[0]
            (force**2).sum().backward()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        assert sorted(times)[len(times) // 2] < 0.040, times


# ==================================================================== config
class TestConfiguration:
    def test_rejects_unknown_method(self):
        with pytest.raises(ValueError, match="method must be one of"):
            LongRangeEnergy(method="fmm")

    @pytest.mark.parametrize(
        "kwargs",
        [{"mesh_dimensions": (8, 8, 8)}, {"mesh_spacing": 1.0}, {"spline_order": 4}],
    )
    @pytest.mark.parametrize("method", ["ewald", "reference"])
    def test_rejects_pme_parameters_under_explicit_sums(self, method, kwargs):
        with pytest.raises(ValueError, match="only apply to method='pme'"):
            LongRangeEnergy(method=method, **kwargs)

    @pytest.mark.parametrize("kwargs", [{"k_cutoff": 3.0}, {"accuracy": 1e-8}])
    def test_rejects_ewald_parameters_under_pme(self, kwargs):
        with pytest.raises(ValueError, match="only apply to method='ewald'"):
            LongRangeEnergy(method="pme", **kwargs)

    def test_k_cutoff_is_derived_from_alpha(self):
        term = LongRangeEnergy(alpha=0.4, method="ewald")
        assert term.k_cutoff == pytest.approx(2.0 * 0.4 * math.sqrt(-math.log(1e-6)))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"alpha": 0.0},
            {"alpha": -1.0},
            {"mesh_spacing": 0.0},
            {"isolated": "dsf"},
            {"rcut": 6.0},
        ],
    )
    def test_rejects_nonsense_parameters(self, kwargs):
        with pytest.raises((ValueError, TypeError)):
            LongRangeEnergy(**kwargs)

    def test_rejects_bad_mesh_dimensions(self):
        with pytest.raises(ValueError, match="three integers"):
            LongRangeEnergy(mesh_dimensions=(8, 8))
        with pytest.raises(ValueError, match="three integers"):
            LongRangeEnergy(mesh_dimensions=(8, 8, 1))

    def test_default_mesh_spacing_rule(self):
        assert LongRangeEnergy(alpha=0.4).mesh_spacing == pytest.approx(1.0)
        assert LongRangeEnergy(alpha=0.7).mesh_spacing == pytest.approx(1.0 / 1.4)

    def test_rejects_missing_or_degenerate_cell(self, device):
        pos, q, cell = random_neutral(device=device)
        with pytest.raises(ValueError, match="requires a cell"):
            LongRangeEnergy(**REFERENCE)(pos, q, None)
        flat = cell.clone()
        flat[2, 2] = 0.0
        with pytest.raises(ValueError, match="non-degenerate cell"):
            LongRangeEnergy(**PME)(pos, q, flat)

    def test_rejects_bad_shapes(self, device):
        pos, q, cell = random_neutral(device=device)
        with pytest.raises(ValueError, match=r"shape \(N,\)"):
            LongRangeEnergy(**REFERENCE)(pos, q[:3], cell)

    def test_wire_is_refused_and_isolated_can_be_refused(self, device):
        pos, q, cell = random_neutral(device=device)
        with pytest.raises(NotImplementedError):
            LongRangeEnergy(**REFERENCE)(
                pos, q, cell, pbc=torch.tensor([[True, False, False]], device=device)
            )
        with pytest.raises(ValueError, match="isolated='refuse'"):
            LongRangeEnergy(isolated="refuse", **REFERENCE)(
                pos, q, cell, pbc=torch.zeros((1, 3), dtype=torch.bool, device=device)
            )

    def test_classify_pbc(self):
        kinds = classify_pbc(
            torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=torch.bool)
        )
        assert kinds["periodic"].tolist() == [True, False, False, False]
        assert kinds["slab"].tolist() == [False, True, False, False]
        assert kinds["wire"].tolist() == [False, False, True, False]
        assert kinds["isolated"].tolist() == [False, False, False, True]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"alpha": 0.35, "mesh_dimensions": (20, 20, 20), "spline_order": 5},
            {"alpha": 0.35, "method": "ewald", "k_cutoff": 3.0},
            {"alpha": 0.35, "method": "reference", "accuracy": 1e-9},
            {
                "alpha": 0.4,
                "mesh_spacing": 0.8,
                "slab_correction": True,
                "pbc": [True, True, False],
                "slab_open_axis_length": 40.0,
            },
            {"alpha": 0.37, "method": "isolated"},
        ],
    )
    def test_serialization_round_trip(self, kwargs):
        term = build_long_range_energy(dict(kwargs))
        restored = build_long_range_energy(term.serialize())
        assert restored.serialize() == term.serialize()
        assert type(restored) is type(term)

    def test_factory_dispatches_on_method(self):
        assert isinstance(
            build_long_range_energy({"method": "isolated", "alpha": 0.4}),
            IsolatedLongRangeEnergy,
        )
        for method in ("pme", "ewald", "reference"):
            assert isinstance(
                build_long_range_energy({"method": method, "alpha": 0.4}),
                LongRangeEnergy,
            )
        assert isinstance(build_long_range_energy({"alpha": 0.4}), LongRangeEnergy)
        with pytest.raises(ValueError, match="method must be one of"):
            build_long_range_energy({"method": "nonsense"})

    def test_term_has_no_parameters_or_buffers(self):
        for kwargs in (PME, TIGHT, REFERENCE, {"method": "isolated"}):
            term = build_long_range_energy({"alpha": 0.4, **kwargs})
            assert list(term.parameters()) == [] and list(term.buffers()) == []
            assert term.state_dict() == {}

    def test_coulomb_constant_matches_ase(self):
        from ase.units import Bohr, Hartree

        assert abs(KE - Hartree * Bohr) <= 1e-12 * KE

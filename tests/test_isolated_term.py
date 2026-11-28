"""The long-range term for graphs with no cell.

The load-bearing claim is not that this term is *reasonable* for a molecule
but that it is the **same quantity** the periodic term computes: grow a cube
around a cluster and the periodic ``recip - self - background`` must converge
onto the direct ``erf`` sum as 1/L^3. That single check would catch a wrong
alpha convention, a missing factor of one half, a self term added or forgotten
and a wrong unit conversion.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
import torch

from mace_er.lr import (
    IsolatedLongRangeEnergy,
    LongRangeEnergy,
    build_long_range_energy,
    isolated_erf_energy_chunked,
)
from mace_er.lr.reference.ewald_torch import isolated_erf_energy_per_atom
from mace_er.units import COULOMB_CONSTANT_EV_A as KE
from tests.oracles.point_charges import random_neutral

DT = torch.float64
ALPHA = 0.4


def cluster(n=8, spread=6.0, seed=0, charged=0.0, device="cpu"):
    """``random_neutral``'s charges in a ``spread`` cube, without the cell."""
    pos, q, _ = random_neutral(n, box=spread, seed=seed, device=device, charge=charged)
    return pos, q


def pairwise_erf(pos, q, alpha=ALPHA):
    """The textbook sum, written out independently of the implementation."""
    c = pos.detach().cpu().numpy()
    qq = q.detach().cpu().numpy()
    total = 0.0
    for i in range(len(qq)):
        for j in range(i + 1, len(qq)):
            r = float(np.linalg.norm(c[i] - c[j]))
            total += qq[i] * qq[j] * math.erf(alpha * r) / r
    return total * KE


def isolated_pbc(num_graphs, device):
    return torch.zeros((num_graphs, 3), dtype=torch.bool, device=device)


class TestMatchesThePeriodicTerm:
    @pytest.mark.gpu  # ~10^6 k-vectors at L = 160 A; the explicit sum needs the GPU
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"method": "ewald", "accuracy": 1e-10},
            {"method": "reference", "accuracy": 1e-10},
        ],
        ids=["ewald", "reference"],
    )
    def test_converges_to_the_periodic_result_as_the_cell_grows(self, request, kwargs):
        """1/L^3 convergence; L = 80/160 always, 320 under --runslow."""
        device = "cuda"
        pos, q = cluster(device=device)
        reference = IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q).sum()
        periodic = LongRangeEnergy(alpha=ALPHA, **kwargs)
        lengths = (
            (80.0, 160.0, 320.0)
            if request.config.getoption("--runslow")
            else (80.0, 160.0)
        )
        diffs = []
        for length in lengths:
            box = torch.eye(3, dtype=DT, device=device) * length
            shifted = pos + length / 2 - 3.0
            diffs.append(abs(float(periodic(shifted, q, box).sum() - reference)))
        assert diffs[0] > diffs[1]
        for coarse, fine in zip(diffs, diffs[1:], strict=False):
            assert coarse / fine == pytest.approx(8.0, rel=0.15)
        assert diffs[1] < 5e-4
        if len(diffs) == 3:
            assert diffs[2] < 2e-4

    def test_matches_a_hand_written_pair_sum(self, device):
        pos, q = cluster(n=6, seed=3, device=device)
        got = float(IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q).sum())
        assert got == pytest.approx(pairwise_erf(pos, q), rel=1e-12)

    def test_no_self_energy_is_left_in(self, device):
        pos = torch.zeros((1, 3), dtype=DT, device=device)
        q = torch.tensor([1.5], dtype=DT, device=device)
        assert float(IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q).sum()) == 0.0

    def test_the_periodic_class_dispatches_isolated_graphs_to_the_same_kernel(
        self, device
    ):
        pos, q = cluster(device=device)
        dummy = (
            torch.eye(3, dtype=DT, device=device) * 44.0
        )  # what MACE gives a molecule
        via_dispatch = LongRangeEnergy(alpha=ALPHA, method="reference")(
            pos, q, dummy, pbc=isolated_pbc(1, device)
        )
        direct = IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q)
        assert torch.allclose(via_dispatch, direct, atol=1e-14)


class TestPhysics:
    def test_invariant_under_translation_and_rotation(self, device):
        pos, q = cluster(device=device)
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        base = float(term(pos, q).sum())
        shifted = float(
            term(pos + torch.tensor([3.1, -2.0, 7.7], dtype=DT, device=device), q).sum()
        )
        assert shifted == pytest.approx(base, rel=1e-12)
        theta = 0.7
        rot = torch.tensor(
            [
                [math.cos(theta), -math.sin(theta), 0.0],
                [math.sin(theta), math.cos(theta), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=DT,
            device=device,
        )
        assert float(term(pos @ rot.T, q).sum()) == pytest.approx(base, rel=1e-12)

    def test_permutation_invariant(self, device):
        pos, q = cluster(device=device)
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        order = torch.randperm(pos.shape[0], device=device)
        assert float(term(pos[order], q[order]).sum()) == pytest.approx(
            float(term(pos, q).sum()), rel=1e-12
        )

    def test_charged_clusters_are_finite_and_correct(self, device):
        """No background is needed without periodic images: an ion is just an ion."""
        for net in (-2.0, -1.0, 1.0, 3.0):
            pos, q = cluster(charged=net, seed=11, device=device)
            assert float(q.sum()) == pytest.approx(net, abs=1e-12)
            got = float(IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q).sum())
            assert math.isfinite(got)
            assert got == pytest.approx(pairwise_erf(pos, q), rel=1e-12)

    def test_batching_matches_graph_by_graph(self, device):
        c0, q0 = cluster(seed=1, device=device)
        c1, q1 = cluster(seed=2, n=5, device=device)
        batch = torch.cat(
            [
                torch.zeros(8, dtype=torch.long, device=device),
                torch.ones(5, dtype=torch.long, device=device),
            ]
        )
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        batched = term(torch.cat([c0, c1]), torch.cat([q0, q1]), batch=batch)
        assert float(batched[:8].sum()) == pytest.approx(
            float(term(c0, q0).sum()), rel=1e-12
        )
        assert float(batched[8:].sum()) == pytest.approx(
            float(term(c1, q1).sum()), rel=1e-12
        )
        # and through the dispatching class, with dummy cells
        dummy = torch.eye(3, dtype=DT, device=device).expand(2, 3, 3) * 44.0
        dispatched = LongRangeEnergy(alpha=ALPHA, method="reference")(
            torch.cat([c0, c1]),
            torch.cat([q0, q1]),
            dummy,
            batch,
            isolated_pbc(2, device),
        )
        assert torch.allclose(dispatched, batched, atol=1e-14)

    def test_graph_mask_removes_a_graph_exactly(self, device):
        c0, q0 = cluster(seed=1, device=device)
        c1, q1 = cluster(seed=2, n=5, device=device)
        batch = torch.cat(
            [
                torch.zeros(8, dtype=torch.long, device=device),
                torch.ones(5, dtype=torch.long, device=device),
            ]
        )
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        masked = term(
            torch.cat([c0, c1]),
            torch.cat([q0, q1]),
            batch=batch,
            graph_mask=torch.tensor([True, False], device=device),
        )
        assert float(masked[8:].abs().max()) == 0.0
        assert torch.allclose(masked[:8], term(c0, q0), atol=1e-14)

    def test_the_dense_kernel_refuses_too_many_atoms_and_auto_switches(self, device):
        pos, q = cluster(n=12, device=device)
        dummy = torch.eye(3, dtype=DT, device=device) * 44.0
        with pytest.raises(ValueError, match="max_isolated_atoms"):
            IsolatedLongRangeEnergy(
                alpha=ALPHA, max_isolated_atoms=10, isolated_kernel="dense"
            )(pos, q)
        with pytest.raises(ValueError, match="max_isolated_atoms"):
            LongRangeEnergy(
                alpha=ALPHA,
                method="reference",
                max_isolated_atoms=10,
                isolated_kernel="dense",
            )(pos, q, dummy, pbc=isolated_pbc(1, device))
        # "auto" (the default) takes the chunked kernel beyond the cap instead
        dense = IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q)
        beyond = IsolatedLongRangeEnergy(alpha=ALPHA, max_isolated_atoms=10)(pos, q)
        assert torch.allclose(beyond, dense, atol=1e-12)
        dispatched = LongRangeEnergy(
            alpha=ALPHA, method="reference", max_isolated_atoms=10
        )(pos, q, dummy, pbc=isolated_pbc(1, device))
        assert torch.allclose(dispatched, dense, atol=1e-12)
        with pytest.raises(ValueError, match="isolated_kernel"):
            IsolatedLongRangeEnergy(alpha=ALPHA, isolated_kernel="sparse")


class TestDifferentiability:
    def test_force_matches_finite_difference(self, device):
        pos, q = cluster(n=6, seed=5, device=device)
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        leaf = pos.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(term(leaf, q).sum(), leaf)
        eps = 1e-6
        for i in (0, 3, 5):
            for k in range(3):
                plus, minus = pos.clone(), pos.clone()
                plus[i, k] += eps
                minus[i, k] -= eps
                fd = float(term(plus, q).sum() - term(minus, q).sum()) / (2 * eps)
                assert float(grad[i, k]) == pytest.approx(fd, abs=1e-8)

    def test_gradcheck_and_gradgradcheck(self, device):
        pos, q = cluster(n=5, seed=6, device=device)
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        inputs = (pos.clone().requires_grad_(True), q.clone().requires_grad_(True))
        assert torch.autograd.gradcheck(
            lambda p, c: term(p, c), inputs, eps=1e-6, atol=1e-6
        )
        assert torch.autograd.gradgradcheck(
            lambda p, c: term(p, c), inputs, eps=1e-6, atol=1e-6
        )

    def test_survives_double_backward_through_a_force_loss(self, device):
        pos, q = cluster(n=5, seed=6, device=device)
        term = IsolatedLongRangeEnergy(alpha=ALPHA)
        leaf = pos.clone().requires_grad_(True)
        c = q.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(term(leaf, c).sum(), leaf, create_graph=True)
        (grad_q,) = torch.autograd.grad(grad.pow(2).sum(), c)
        assert torch.isfinite(grad_q).all() and float(grad_q.abs().sum()) > 0.0

    def test_coincident_atoms_do_not_produce_nan_gradients(self, device):
        """sqrt(0) has an infinite derivative: the diagonal is removed before the square root."""
        pos = torch.zeros((3, 3), dtype=DT, device=device)
        pos[1, 0] = 1.5
        pos[2, 1] = 2.5
        q = torch.tensor([1.0, -0.5, -0.5], dtype=DT, device=device)
        leaf = pos.clone().requires_grad_(True)
        (grad,) = torch.autograd.grad(
            IsolatedLongRangeEnergy(alpha=ALPHA)(leaf, q).sum(), leaf
        )
        assert torch.isfinite(grad).all()
        # two atoms exactly on top of each other: the small-r series branch
        pos2 = torch.zeros((2, 3), dtype=DT, device=device)
        q2 = torch.tensor([1.0, -1.0], dtype=DT, device=device)
        energy = IsolatedLongRangeEnergy(alpha=ALPHA)(pos2, q2).sum()
        assert float(energy) == pytest.approx(
            -(2 * ALPHA / math.sqrt(math.pi)) * KE, rel=1e-12
        )


class TestConfiguration:
    def test_periodic_only_settings_are_refused(self):
        for bad in (
            {"slab_correction": True},
            {"pbc": [True, True, False]},
            {"mesh_dimensions": [8, 8, 8]},
            {"mesh_dimensions": np.array([8, 8, 8])},  # no elementwise `!=`
            {"pbc": np.array([True, True, False])},
            {"k_cutoff": 1.0},
            {"slab_open_axis_length": 40.0},
        ):
            with pytest.raises(ValueError, match="do not apply to"):
                IsolatedLongRangeEnergy(alpha=0.4, **bad)

    def test_schema_defaults_are_not_mistaken_for_settings(self):
        from mace_er.lr.term import DEFAULT_ACCURACY, DEFAULT_SPLINE_ORDER

        term = IsolatedLongRangeEnergy(
            method="isolated",
            alpha=0.4,
            mesh_spacing=None,
            mesh_dimensions=None,
            spline_order=DEFAULT_SPLINE_ORDER,
            k_cutoff=None,
            accuracy=DEFAULT_ACCURACY,
            slab_correction=False,
            pbc=None,
        )
        assert term.alpha == 0.4

    def test_rejects_nonpositive_alpha(self):
        with pytest.raises(ValueError, match="alpha must be positive"):
            IsolatedLongRangeEnergy(alpha=0.0)

    def test_serialization_round_trip(self):
        term = IsolatedLongRangeEnergy(alpha=0.37)
        restored = build_long_range_energy(term.serialize())
        assert isinstance(restored, IsolatedLongRangeEnergy) and restored.alpha == 0.37

    def test_needs_cell_distinguishes_the_two(self):
        assert IsolatedLongRangeEnergy(alpha=0.4).needs_cell is False
        assert LongRangeEnergy(alpha=0.4, method="reference").needs_cell is True


class TestChunkedKernel:
    """``isolated_erf_energy_chunked`` (mace_er.lr.isolated) is the dense kernel's
    equal: energies and both first derivatives under any cotangent, the series
    branch, batching, in blocks that exercise the tail; no second derivatives."""

    @staticmethod
    def grads(fn, pos, q, w, **kw):
        p = pos.clone().requires_grad_(True)
        c = q.clone().requires_grad_(True)
        e = fn(p, c, ALPHA, **kw)
        dr, dq = torch.autograd.grad((e * w).sum(), (p, c))
        return e.detach(), dq, dr

    def test_matches_the_dense_kernel_with_any_cotangent(self, device):
        pos, q = cluster(n=37, spread=9.0, seed=4, device=device)
        pos[1] = pos[0] + 1e-4  # a near-coincident pair: the series branch
        rng = np.random.default_rng(5)
        w = torch.tensor(rng.normal(size=37), dtype=DT, device=device)
        dense = self.grads(isolated_erf_energy_per_atom, pos, q, w)
        chunked = self.grads(
            isolated_erf_energy_chunked, pos, q, w, chunk=16, compile=False
        )
        for a, b in zip(dense, chunked, strict=True):
            assert torch.allclose(a, b, atol=1e-13, rtol=0)

    def test_batches_keep_graphs_apart(self, device):
        c0, q0 = cluster(seed=1, device=device)
        c1, q1 = cluster(seed=2, n=5, device=device)
        batch = torch.cat(
            [
                torch.zeros(8, dtype=torch.long, device=device),
                torch.ones(5, dtype=torch.long, device=device),
            ]
        )
        pos, q = torch.cat([c0, c1]), torch.cat([q0, q1])
        w = torch.ones(13, dtype=DT, device=device)
        dense = self.grads(isolated_erf_energy_per_atom, pos, q, w, batch=batch)
        chunked = self.grads(
            isolated_erf_energy_chunked, pos, q, w, batch=batch, chunk=4, compile=False
        )
        for a, b in zip(dense, chunked, strict=True):
            assert torch.allclose(a, b, atol=1e-13, rtol=0)

    def test_gradcheck_passes_and_double_backward_is_refused(self, device):
        pos, q = cluster(n=5, seed=6, device=device)
        inputs = (pos.clone().requires_grad_(True), q.clone().requires_grad_(True))

        def fn(p, c):
            return isolated_erf_energy_chunked(p, c, ALPHA, chunk=2, compile=False)

        assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=1e-6)
        with pytest.raises(RuntimeError, match="first derivatives only"):
            torch.autograd.grad(fn(*inputs).sum(), inputs[0], create_graph=True)

    def test_position_dependent_charges_cannot_hide_a_missing_double_backward(self):
        pos = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.2, 0.3]], requires_grad=True)
        weight = torch.tensor(0.6, requires_grad=True)
        q = weight * torch.sin(pos[:, 0] + 0.4)
        energy = isolated_erf_energy_chunked(pos, q, ALPHA).sum()
        # once_differentiable alone silently detaches dE/dq: the charge head
        # still supplies a graph, so a force loss can return a partial gradient.
        with pytest.raises(RuntimeError, match="first derivatives only"):
            torch.autograd.grad(energy, pos, create_graph=True)

    def test_compile_failure_warns_once_and_preserves_energy_and_forces(
        self, monkeypatch
    ):
        import mace_er.lr.isolated as isolated

        calls = []

        def unavailable(*args):
            calls.append(1)
            raise RuntimeError()  # even an empty message must allow the fallback

        monkeypatch.setattr(isolated, "_COMPILE_OK", True)
        monkeypatch.setattr(
            isolated, "_compiled_blocks", lambda: (unavailable, unavailable)
        )
        pos, q = cluster(n=5)
        weights = torch.linspace(-1.0, 1.0, len(q))
        expected = self.grads(isolated_erf_energy_per_atom, pos, q, weights)
        with pytest.warns(RuntimeWarning, match="torch.compile") as caught:
            actual = self.grads(
                isolated_erf_energy_chunked, pos, q, weights, chunk=2, compile=True
            )
        assert len(calls) == len(caught) == 1
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=1e-13, rtol=0)

    def test_out_of_memory_is_not_mistaken_for_a_compile_failure(self, monkeypatch):
        """A CUDA out-of-memory error in the compiled blocks propagates (the
        engine's own back-off handles it): falling back to the eager blocks,
        which need more memory, would hide it and keep the compile off."""
        import mace_er.lr.isolated as isolated

        def oom(*args):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")

        monkeypatch.setattr(isolated, "_COMPILE_OK", True)
        monkeypatch.setattr(isolated, "_compiled_blocks", lambda: (oom, oom))
        pos, q = cluster(n=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(torch.cuda.OutOfMemoryError):
                isolated_erf_energy_chunked(pos, q, ALPHA, chunk=2, compile=True)
        assert isolated._COMPILE_OK

    def test_coincident_atoms_stay_finite(self, device):
        pos2 = torch.zeros((2, 3), dtype=DT, device=device)
        q2 = torch.tensor([1.0, -1.0], dtype=DT, device=device)
        leaf = pos2.clone().requires_grad_(True)
        e = isolated_erf_energy_chunked(leaf, q2, ALPHA, compile=False)
        assert float(e.sum()) == pytest.approx(
            -(2 * ALPHA / math.sqrt(math.pi)), rel=1e-12
        )
        (g,) = torch.autograd.grad(e.sum(), leaf)
        assert torch.isfinite(g).all()

    def test_the_terms_dispatch_to_it(self, device):
        pos, q = cluster(n=12, device=device)
        dense = IsolatedLongRangeEnergy(alpha=ALPHA)(pos, q)
        chunked = IsolatedLongRangeEnergy(alpha=ALPHA, isolated_kernel="chunked")
        assert torch.allclose(dense, chunked(pos, q), atol=1e-12)
        restored = build_long_range_energy(chunked.serialize())
        assert restored.isolated_kernel == "chunked"
        periodic = LongRangeEnergy(
            alpha=ALPHA, method="reference", isolated_kernel="chunked"
        )
        assert periodic.serialize()["isolated_kernel"] == "chunked"
        assert (
            "isolated_kernel"
            not in LongRangeEnergy(alpha=ALPHA, method="reference").serialize()
        )

    @pytest.mark.gpu
    def test_a_large_cluster_matches_dense_and_float32_is_close(self):
        device = "cuda"
        n = 6000
        rng = np.random.default_rng(8)
        pos = torch.tensor(rng.uniform(0.0, 40.0, size=(n, 3)), dtype=DT, device=device)
        q = rng.normal(size=n)
        q = torch.tensor(q - q.mean(), dtype=DT, device=device)
        w = torch.ones(n, dtype=DT, device=device)
        dense = self.grads(isolated_erf_energy_per_atom, pos, q, w)
        compiled = self.grads(isolated_erf_energy_chunked, pos, q, w, compile=True)
        eager = self.grads(isolated_erf_energy_chunked, pos, q, w, compile=False)
        for a, b in zip(dense, compiled, strict=True):
            assert torch.allclose(a, b, atol=1e-10, rtol=0)
        for a, b in zip(compiled, eager, strict=True):
            assert torch.allclose(a, b, atol=1e-10, rtol=0)
        single = self.grads(
            isolated_erf_energy_chunked, pos.float(), q.float(), w.float(), compile=True
        )
        assert float((single[0].double() - dense[0]).abs().max()) < 2e-5
        assert float((single[1].double() - dense[1]).abs().max()) < 5e-5
        assert float((single[2].double() - dense[2]).abs().max()) < 2e-5

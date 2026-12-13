"""MACEER with latent quadrupoles (docs/multipoles.md).

The ``quadrupole_net`` block: MACELES's readout (the linear ``1o`` outer
products plus a ``2e`` linear readout when the features have ``2e``), scaled
and made traceless; the quadrupoles' energy, potential, field and field
gradient on the explicit k-sum; forces, virials and the force loss; the
induced terms responding to the quadrupoles; ``-uQ`` and ``-uQiqiu`` as the
water runs configured them. On a GPU: PME against the k-sum, the engine
against the calculator, cuEquivariance against e3nn. Models without the
block do not change (tests/test_multipole_model.py).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from e3nn import o3

from mace_er.argcheck import LongRangeSettings
from mace_er.model import MACEER
from tests.model_utils import (
    base_config,
    fd_forces,
    fd_virials,
    rocksalt_slab,
    to_batch,
    water_box,
    water_cluster,
)
from tests.test_multipole_model import (
    multipole_lr,
    random_rotation,
    rotated,
)

HIDDEN_L2 = o3.Irreps("8x0e+8x1o+8x2e")
HIDDEN_WATER = o3.Irreps("8x0e+8x1o")  # the water runs' 128x0e + 128x1o, scaled down
QUAD_KEYS = ("quadrupoles", "field_gradient")


def quad_lr(*, scale=0.3, irreps="auto", **kw):
    """``multipole_lr`` plus ``quadrupole_net``; ``scale`` above Cheng's 0.1 so
    the quadrupoles' terms are far above round-off in a random model."""
    block = multipole_lr(**kw)
    block["quadrupole_net"] = {"quadrupole_scale": scale, "quadrupole_irreps": irreps}
    return block


def u_q(**kw):
    """``-uQ``: dipoles and quadrupoles, no induced terms."""
    return quad_lr(kappa=False, alpha=False, **kw)


def u_q_iq_iu(**kw):
    """``-uQiqiu`` as Cheng's water ``les.yaml``: anisotropic α from 0e and 1o
    with squared 1o weights (no 2e features), induced charges."""
    block = quad_lr(**kw)
    block["induced_dipole"].update(alpha_irreps="0e+1o", alpha_1o_weights_positive=True)
    return block


def model_of(lr, hidden=HIDDEN_L2, num_interactions=2, heads=("Default",), seed=0):
    torch.manual_seed(seed)
    config = base_config(num_interactions=num_interactions, heads=heads)
    config["hidden_irreps"] = hidden
    return MACEER(lr_arguments=lr, **config)


def traceless_ok(q, atol=1e-12):
    return bool(
        torch.allclose(q, q.transpose(-1, -2), atol=atol)
        and q.diagonal(dim1=-2, dim2=-1).sum(-1).abs().max() < atol
    )


# ====================================================================
class TestSettings:
    def test_round_trip_and_defaults(self):
        settings = LongRangeSettings.from_dict(u_q(), r_max=5.0)
        assert settings.quadrupole_net.quadrupole_scale == 0.3
        assert settings.quadrupole_net.parts is None  # auto
        again = LongRangeSettings.from_dict(settings.to_dict(), r_max=5.0)
        assert again.to_dict() == settings.to_dict()
        assert settings.multipoles and settings.needs_vector_features
        plain = LongRangeSettings.from_dict(multipole_lr(), r_max=5.0)
        assert plain.quadrupole_net is None and "quadrupole_net" not in plain.to_dict()

    @pytest.mark.parametrize(
        "change, message",
        [
            ({"quadrupole_irreps": "3o"}, "quadrupole_irreps"),
            ({"quadrupole_irreps": "1o+1o"}, "quadrupole_irreps"),
            ({"quadrupole_scale": 0.0}, "quadrupole_scale"),
            ({"bogus": 1}, "unknown"),
        ],
    )
    def test_bad_blocks_are_refused(self, change, message):
        block = u_q()
        block["quadrupole_net"].update(change)
        with pytest.raises(ValueError, match=message):
            LongRangeSettings.from_dict(block, r_max=5.0)

    def test_pme_needs_spline_order_five(self):
        block = u_q(method="pme")
        block["reciprocal"]["spline_order"] = 4
        with pytest.raises(ValueError, match="spline_order >= 5"):
            LongRangeSettings.from_dict(block, r_max=5.0)

    def test_the_parts_follow_the_features(self):
        both = model_of(u_q())
        assert both.multipoles.quadrupole_1o_blocks is not None
        assert both.multipoles.quadrupole_2e_blocks is not None
        water = model_of(u_q(), hidden=HIDDEN_WATER)
        assert water.multipoles.quadrupole_1o_blocks is not None
        assert water.multipoles.quadrupole_2e_blocks is None
        only = model_of(u_q(irreps="2e"))
        assert only.multipoles.quadrupole_1o_blocks is None
        with pytest.raises(ValueError, match="2e part of the quadrupoles"):
            model_of(u_q(irreps="2e"), hidden=HIDDEN_WATER)

    def test_the_mesh_rule_of_quadrupole_models(self):
        """h <= 1/(3.8 alpha) for models with quadrupoles (the user's choice of
        2026-11-24), 1/(2.7 alpha) for dipoles and induced terms, everywhere
        the mesh is chosen: the training default, and the follow rule of the
        calculator and the engine."""
        from mace_er.lr.system import SystemMultipoleEnergy
        from mace_er.lr.term import pme_mesh

        assert pme_mesh([12.0] * 3, 0.5, None, None, True, multipoles=True) == (17,) * 3
        assert (
            pme_mesh(
                [12.0] * 3, 0.5, None, None, True, multipoles=True, quadrupoles=True
            )
            == (23,) * 3
        )
        bare = {"reciprocal": {"alpha": 0.5, "method": "pme"}}
        spacing = {
            name: LongRangeSettings.from_dict(lr | bare, r_max=5.0).reciprocal[
                "mesh_spacing"
            ]
            for name, lr in (("quad", u_q()), ("dip", multipole_lr()))
        }
        assert abs(spacing["quad"] - 1.0 / (3.8 * 0.5)) < 1e-12
        assert abs(spacing["dip"] - 1.0 / (2.7 * 0.5)) < 1e-12
        for lr, expected in ((u_q(method="pme"), 76), (multipole_lr(method="pme"), 54)):
            model = model_of(lr, num_interactions=1)
            small = SystemMultipoleEnergy.for_model(
                model, np.eye(3) * 12.0, (True,) * 3
            )
            assert (
                tuple(small.term.mesh_dimensions) == (24,) * 3
            )  # the trained 24^3 stays
            big = SystemMultipoleEnergy.for_model(model, np.eye(3) * 40.0, (True,) * 3)
            # ceil(3.8 * 0.5 * 40) = 76 with quadrupoles, ceil(2.7 * 0.5 * 40) = 54 without
            assert tuple(big.term.mesh_dimensions) == (expected,) * 3

    def test_parameter_count_of_the_linear_block(self):
        """One 1o block on c x 0e + c x 1o features: Linear 2 c² plus weights
        c² + c, the paper's Table I count (49,280 at c = 128)."""
        water = model_of(u_q(), hidden=HIDDEN_WATER, num_interactions=1)
        c = 8
        count = sum(
            p.numel() for p in water.multipoles.quadrupole_1o_blocks.parameters()
        )
        assert count == 2 * c * c + c * c + c


# ====================================================================
class TestReadout:
    @pytest.fixture(scope="class")
    def model(self):
        return model_of(u_q_iq_iu())

    def test_quadrupoles_are_traceless_and_both_parts_contribute(self, model):
        out = model(to_batch([water_box(4, 6.0, 2)]), compute_force=False)
        assert traceless_ok(out["quadrupoles"])
        assert traceless_ok(out["field_gradient"], atol=1e-10)
        assert out["quadrupoles"].abs().max() > 1e-3
        for name in ("quadrupole_1o_blocks", "quadrupole_2e_blocks"):
            alone = copy.deepcopy(model)
            setattr(alone.multipoles, name, None)
            q = alone(to_batch([water_box(4, 6.0, 2)]), compute_force=False)[
                "quadrupoles"
            ]
            assert (q - out["quadrupoles"]).abs().max() > 1e-4, name

    def test_rotation(self, model):
        atoms = water_box(4, 6.0, 2)
        r = torch.tensor(random_rotation(3), dtype=torch.float64)
        a = model(to_batch([atoms]), compute_force=True)
        b = model(to_batch([rotated(atoms, r.numpy())]), compute_force=True)
        assert torch.allclose(b["energy"], a["energy"], atol=1e-10)
        assert torch.allclose(b["forces"], a["forces"] @ r.T, atol=1e-9)
        for key in ("quadrupoles", "field_gradient"):
            assert torch.allclose(b[key], r @ a[key] @ r.T, atol=1e-9), key
        assert torch.allclose(b["potential"], a["potential"], atol=1e-9)

    def test_inversion_keeps_the_quadrupoles(self, model):
        atoms = water_cluster(3, seed=1)
        flipped = atoms.copy()
        flipped.positions = -atoms.positions
        a = model(to_batch([atoms]), compute_force=False)
        b = model(to_batch([flipped]), compute_force=False)
        assert torch.allclose(b["quadrupoles"], a["quadrupoles"], atol=1e-10)
        assert torch.allclose(b["dipoles"], -a["dipoles"], atol=1e-10)
        assert torch.allclose(b["energy"], a["energy"], atol=1e-10)

    def test_two_heads_share_the_quadrupoles(self):
        heads = ("pt_head", "Default")
        model = model_of(u_q_iq_iu(), heads=heads)
        atoms = water_box(4, 6.0, 2)
        a = model(
            to_batch([atoms], heads=heads, head_names=["pt_head"]), compute_force=False
        )
        b = model(
            to_batch([atoms], heads=heads, head_names=["Default"]), compute_force=False
        )
        assert torch.equal(a["quadrupoles"], b["quadrupoles"])

    def test_added_keys_follow_the_remove_pt_head_rule(self):
        model = model_of(u_q(), heads=("pt_head", "Default"))
        sd = model.state_dict()
        added = [k for k in sd if "quadrupole" in k or k == "lr_quad_prefactor"]
        assert added
        for key in added:
            assert not any(bad in key for bad in ("readouts", "scale", "shift")), key
        assert sd["lr_quad_prefactor"].dim() == 0

    def test_a_changed_prefactor_is_refused_on_load(self):
        model = model_of(u_q())
        other = model_of(u_q(scale=0.2))
        with pytest.raises(ValueError, match="quadrupole_scale"):
            other.load_state_dict(model.state_dict())


# ====================================================================
class TestEnergy:
    @pytest.mark.parametrize("slab", [False, True], ids=["bulk+cluster", "slab"])
    def test_forces_and_virials_match_finite_differences(self, slab):
        model = model_of(u_q_iq_iu(slab=slab))
        frames = (
            [rocksalt_slab()]
            if slab
            else [water_box(4, 6.0, 0), water_cluster(3, seed=1)]
        )
        data = to_batch(frames)
        out = model(data, training=True, compute_force=True, compute_virials=True)
        numeric = fd_forces(model, data, atoms=[0, 4, 9], h=1e-4)
        assert (out["forces"][[0, 4, 9]] - numeric).abs().max() < 1e-6 * max(
            1.0, float(numeric.abs().max())
        )
        virials = fd_virials(model, data)
        periodic = data["pbc"].all(dim=1) if not slab else data["pbc"].any(dim=1)
        assert (out["virials"][periodic] - virials[periodic]).abs().max() < 1e-7

    def test_the_quadrupoles_change_the_energy_and_the_induced_terms(self):
        data = to_batch([water_box(4, 6.0, 0)])
        with_q = model_of(u_q_iq_iu())
        out = with_q(data, compute_force=False)
        muted = copy.deepcopy(with_q)
        muted.lr_quad_prefactor.zero_()
        bare = muted(data, compute_force=False)
        assert torch.equal(bare["quadrupoles"], torch.zeros_like(bare["quadrupoles"]))
        # How much the quadrupoles change these outputs depends on the
        # environment. In the CI's environment, without cuequivariance, the
        # energy changes by 4.8e-5 eV; with cuequivariance installed it
        # changes by more than 1e-4 eV. A quadrupole term that never reached
        # these outputs would leave a difference at float64 round-off, far
        # below 1e-8.
        assert (out["lr_energy"] - bare["lr_energy"]).abs().max() > 1e-8
        for key in ("potential", "field", "induced_charges", "induced_dipoles"):
            assert (out[key] - bare[key]).abs().max() > 1e-8, key

    def test_a_force_loss_step_reaches_every_quadrupole_parameter(self):
        model = model_of(u_q_iq_iu())
        data = to_batch([water_box(4, 6.0, 0), water_cluster(3, seed=1)])
        out = model(data, training=True, compute_force=True)
        loss = out["energy"].square().sum() + out["forces"].square().sum()
        loss.backward()
        names = [n for n, _ in model.multipoles.named_parameters() if "quadrupole" in n]
        assert names
        missing = [
            n
            for n, p in model.multipoles.named_parameters()
            if "quadrupole" in n
            and (p.grad is None or float(p.grad.abs().max()) == 0.0)
        ]
        assert not missing, missing

    @pytest.mark.parametrize("builder", [u_q, u_q_iq_iu], ids=["-uQ", "-uQiqiu"])
    def test_the_water_configurations_build_and_train(self, builder):
        model = model_of(builder(big=False), hidden=HIDDEN_WATER, num_interactions=1)
        data = to_batch([water_box(4, 6.0, 0)])
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(3):
            optimizer.zero_grad()
            out = model(data, training=True, compute_force=True)
            loss = out["energy"].square().sum() + out["forces"].square().sum()
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        assert all(np.isfinite(losses))
        assert traceless_ok(out["quadrupoles"].detach())


# ====================================================================
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestOnTheGPU:
    def test_a_model_on_pme_matches_the_same_model_on_the_explicit_sum(self):
        model = model_of(u_q_iq_iu(method="pme")).to("cuda")
        data = to_batch([water_box(4, 6.0, 0), water_box(3, 6.0, 1)], device="cuda")
        pme = model(data, training=True, compute_force=True, compute_virials=True)
        model.set_long_range(method="reference", accuracy=1e-12)
        ref = model(data, training=True, compute_force=True, compute_virials=True)
        for key in (
            "energy",
            "forces",
            "virials",
            "induced_charges",
            "field",
            *QUAD_KEYS,
        ):
            scale = ref[key].abs().max()
            assert (pme[key] - ref[key]).abs().max() < 1e-4 * scale, key

    def test_cueq_round_trip_is_exact_in_float64(self):
        from mace_er import cueq
        from mace_er.io import data_loader

        if not cueq.available():
            pytest.skip("cuEquivariance is not installed")
        model = model_of(u_q_iq_iu(method="pme")).to("cuda").eval()
        atoms = water_box(8, box=9.0, seed=1)
        batch = (
            next(iter(data_loader(model, [atoms], batch_size=1))).to("cuda").to_dict()
        )

        def run(m):
            return m(
                dict(batch), training=False, compute_force=True, compute_stress=True
            )

        ref = run(model)
        fast = cueq.to_cueq(model)
        back = cueq.to_e3nn(fast)
        for other, atol in ((run(fast), 1e-8), (run(back), 1e-11)):
            for key in ("energy", "forces", "stress", *QUAD_KEYS, "induced_dipoles"):
                torch.testing.assert_close(
                    other[key], ref[key], rtol=0, atol=atol, msg=key
                )

    @pytest.mark.parametrize("system", ["box", "slab", "cluster"])
    def test_the_engine_is_the_calculator(self, system):
        from tests.test_engine_multipoles import calculator_results, engine_results

        atoms = {
            "box": lambda: water_box(8, box=9.0, seed=0),
            "slab": lambda: rocksalt_slab(reps=3),
            "cluster": lambda: water_cluster(3, seed=1),
        }[system]()
        model = (
            model_of(u_q_iq_iu(method="pme", slab=system == "slab"), num_interactions=1)
            .to(device="cuda", dtype=torch.float64)
            .eval()
        )
        calc = calculator_results(model, atoms)
        eng = engine_results(model, atoms)
        assert abs(float(eng["energy"]) - calc["energy"]) < 1e-9
        np.testing.assert_allclose(eng["force"], calc["forces"], atol=1e-9)
        for key in ("quadrupoles", "field_gradient", "potential", "induced_charges"):
            np.testing.assert_allclose(eng[key], calc[key], atol=1e-9, err_msg=key)

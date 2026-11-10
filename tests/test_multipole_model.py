"""MACELR with latent dipoles, induced charges and induced dipoles (docs/multipoles.md).

The full last layer on mace-torch 0.3.15, the u / κ / α readouts, and the
model's energy, forces and virials with every term on, on the explicit k-sum
(the PME route is checked on a GPU by tests/test_multipole_pme.py). Charge-only
models must not change at all.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from e3nn import o3
from mace import modules
from mace.tools.scatter import scatter_sum

from mace_lr.model import MACELR
from mace_lr.register import extract_config_mace_model
from tests.model_utils import (
    REFERENCE_LR,
    base_config,
    fd_forces,
    fd_virials,
    make_model,
    rocksalt_slab,
    to_batch,
    water_box,
    water_cluster,
)

HIDDEN = o3.Irreps("8x0e+8x1o+8x2e")
MULTIPOLE_KEYS = (
    "dipoles",
    "kappa",
    "atomic_polarizability",
    "potential",
    "field",
    "induced_charges",
    "induced_dipoles",
)


def multipole_lr(
    *,
    dipoles=True,
    kappa=True,
    alpha="aniso",
    neutral=True,
    slab=False,
    big=True,
    method="reference",
):
    """A long_range block with the multipole terms on. ``big`` raises the
    prefactors so the induced terms are far above round-off in a random model."""
    block = {
        "charge_net": {"type": "copy_readouts", "charge_scale": 0.3, "envelope": None},
        "reciprocal": dict(REFERENCE_LR["reciprocal"]),
    }
    if method == "pme":
        block["reciprocal"] = {
            "alpha": 0.5,
            "method": "pme",
            "mesh_dimensions": [24] * 3,
        }
    if slab:
        block["reciprocal"].update(slab_correction=True, slab_open_axis_length=30.0)
    if dipoles:
        block["dipole_net"] = {"dipole_scale": 0.3 if big else 0.1}
    if kappa:
        block["induced_charge"] = {
            "kappa_scale": 1.0 if big else 0.01,
            "neutral": neutral,
        }
    if alpha:
        block["induced_dipole"] = {
            "alpha_scale": 0.3 if big else 0.01,
            "anisotropic": alpha == "aniso",
        }
    return block


def multipole_model(lr=None, num_interactions=2, heads=("Default",), seed=0, **cfg):
    torch.manual_seed(seed)
    config = base_config(num_interactions=num_interactions, heads=heads, **cfg)
    config["hidden_irreps"] = HIDDEN
    return MACELR(lr_arguments=lr or multipole_lr(), **config)


def stock(num_interactions, seed=0):
    torch.manual_seed(seed)
    config = base_config(num_interactions=num_interactions)
    config["hidden_irreps"] = HIDDEN
    return modules.ScaleShiftMACE(**config)


def shapes(module):
    return {k: tuple(v.shape) for k, v in module.state_dict().items()}


def rotated(atoms, rotation):
    out = atoms.copy()
    out.positions = atoms.positions @ rotation.T
    if atoms.cell.rank == 3:
        out.set_cell(np.asarray(atoms.cell) @ rotation.T, scale_atoms=False)
    return out


def random_rotation(seed=0):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


# ====================================================================
class TestLastLayer:
    def test_one_layer_keeps_the_irreps_of_a_first_layer(self):
        """The rebuilt layer has the shapes MACE builds for a first layer that
        is not the last one (ChengUCB's keep_last_layer_irreps, models.py)."""
        model = multipole_model(num_interactions=1)
        reference = stock(2)
        for name in ("interactions", "products", "readouts"):
            assert shapes(getattr(model, name)[0]) == shapes(
                getattr(reference, name)[0]
            )
        assert o3.Irreps(str(model.products[0].linear.irreps_out)) == HIDDEN

    def test_two_layers_keep_the_irreps_of_a_middle_layer(self):
        model = multipole_model(num_interactions=2)
        reference = stock(3)
        assert shapes(model.interactions[1]) == shapes(reference.interactions[1])
        assert shapes(model.products[1]) == shapes(reference.products[1])
        # the non-linear readout reads only the scalars: the stock shapes
        assert shapes(model.readouts[1]) == shapes(stock(2).readouts[1])

    def test_kappa_and_isotropic_alpha_leave_the_layer_scalar(self):
        lr = multipole_lr(dipoles=False, alpha="iso")
        model = multipole_model(lr)
        assert o3.Irreps(str(model.products[-1].linear.irreps_out)) == o3.Irreps("8x0e")

    def test_a_rebuilt_model_has_the_same_architecture(self):
        for n in (1, 2):
            model = multipole_model(num_interactions=n)
            again = MACELR(**extract_config_mace_model(model))
            assert shapes(again) == shapes(model)
            again.load_state_dict(model.state_dict())


class TestChargeOnlyModelsAreUnchanged:
    def test_no_new_keys_outputs_or_layers(self):
        model = make_model()
        assert model.multipoles is None
        new = {"lr_u_prefactor", "lr_kappa_prefactor", "lr_alpha_prefactor"}
        assert not any(
            k.startswith("multipoles.") or k in new for k in model.state_dict()
        )
        assert o3.Irreps(str(model.products[-1].linear.irreps_out)) == o3.Irreps(
            "16x0e"
        )
        out = model(to_batch([water_box(3, 6.0, 0)]), compute_force=True)
        assert not set(MULTIPOLE_KEYS) & set(out)


# ====================================================================
class TestReadouts:
    @pytest.fixture(scope="class")
    def model(self):
        return multipole_model()

    def test_rotation(self, model):
        atoms = water_box(4, 6.0, 2)
        rotation = random_rotation(3)
        r = torch.tensor(rotation, dtype=torch.float64)
        a = model(to_batch([atoms]), compute_force=True)
        b = model(to_batch([rotated(atoms, rotation)]), compute_force=True)
        assert torch.allclose(b["energy"], a["energy"], atol=1e-10)
        assert torch.allclose(b["forces"], a["forces"] @ r.T, atol=1e-9)
        assert torch.allclose(b["dipoles"], a["dipoles"] @ r.T, atol=1e-10)
        assert torch.allclose(b["field"], a["field"] @ r.T, atol=1e-9)
        assert torch.allclose(b["kappa"], a["kappa"], atol=1e-12)
        assert torch.allclose(b["potential"], a["potential"], atol=1e-9)
        assert torch.allclose(
            b["atomic_polarizability"], r @ a["atomic_polarizability"] @ r.T, atol=1e-10
        )

    def test_inversion_flips_dipoles_only(self, model):
        atoms = water_cluster(3, seed=1)
        flipped = atoms.copy()
        flipped.positions = -atoms.positions
        a = model(to_batch([atoms]), compute_force=False)
        b = model(to_batch([flipped]), compute_force=False)
        assert torch.allclose(b["dipoles"], -a["dipoles"], atol=1e-10)
        assert torch.allclose(
            b["atomic_polarizability"], a["atomic_polarizability"], atol=1e-10
        )
        assert torch.allclose(b["energy"], a["energy"], atol=1e-10)

    def test_polarizability_is_symmetric_and_the_parts_all_contribute(self, model):
        out = model(to_batch([water_box(4, 6.0, 2)]), compute_force=False)
        alpha = out["atomic_polarizability"]
        assert torch.allclose(alpha, alpha.transpose(-1, -2), atol=1e-14)
        anisotropy = alpha - alpha.diagonal(dim1=-2, dim2=-1).mean(-1)[
            :, None, None
        ] * torch.eye(3)
        assert anisotropy.abs().max() > 1e-3 * alpha.abs().max()

    def test_permuting_atoms_permutes_the_outputs(self, model):
        atoms = water_box(4, 6.0, 2)
        order = np.random.default_rng(0).permutation(len(atoms))
        a = model(to_batch([atoms]), compute_force=False)
        b = model(to_batch([atoms[order]]), compute_force=False)
        for key in (
            "dipoles",
            "kappa",
            "atomic_polarizability",
            "induced_charges",
            "field",
        ):
            assert torch.allclose(b[key], a[key][order], atol=1e-10), key

    def test_positive_maps(self):
        lr = multipole_lr(alpha="aniso")
        lr["induced_dipole"]["positive"] = True
        out = multipole_model(lr)(to_batch([water_box(4, 6.0, 2)]), compute_force=False)
        assert bool((out["kappa"] >= 0).all())
        assert bool(
            (torch.linalg.eigvalsh(out["atomic_polarizability"]) >= -1e-14).all()
        )

    def test_two_heads_share_the_vectors_and_own_the_scalars(self):
        heads = ("pt_head", "Default")
        model = multipole_model(heads=heads)
        atoms = water_box(4, 6.0, 2)
        a = model(
            to_batch([atoms], heads=heads, head_names=["pt_head"]), compute_force=False
        )
        b = model(
            to_batch([atoms], heads=heads, head_names=["Default"]), compute_force=False
        )
        assert torch.equal(a["dipoles"], b["dipoles"])
        assert not torch.allclose(a["kappa"], b["kappa"])


# ====================================================================
class TestEnergy:
    @pytest.mark.parametrize("neutral", [True, False], ids=["neutral", "cheng"])
    def test_induced_charges_keep_every_graph_at_its_total(self, neutral):
        model = multipole_model(multipole_lr(neutral=neutral))
        frames = [water_box(4, 6.0, 0, total_charge=1.0), water_box(3, 6.0, 1)]
        data = to_batch(frames)
        out = model(data, compute_force=False)
        totals = scatter_sum(
            out["charges"] + out["induced_charges"], data["batch"], dim=0
        )
        if neutral:
            assert torch.allclose(
                totals, torch.tensor([1.0, 0.0], dtype=totals.dtype), atol=1e-12
            )
        else:
            assert (
                totals - torch.tensor([1.0, 0.0], dtype=totals.dtype)
            ).abs().max() > 1e-6

    @pytest.mark.parametrize("slab", [False, True], ids=["bulk+cluster", "slab"])
    def test_forces_and_virials_match_finite_differences(self, slab):
        model = multipole_model(multipole_lr(slab=slab))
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

    def test_the_induced_terms_change_the_energy(self):
        data = to_batch([water_box(4, 6.0, 0)])
        full = multipole_model()(data, compute_force=False)["lr_energy"]
        bare = multipole_model(multipole_lr(kappa=False, alpha=False))(
            data, compute_force=False
        )["lr_energy"]
        assert (full - bare).abs().max() > 1e-4

    def test_a_training_step_reaches_every_multipole_parameter(self):
        model = multipole_model()
        data = to_batch([water_box(4, 6.0, 0), water_cluster(3, seed=1)])
        out = model(data, training=True, compute_force=True)
        loss = out["energy"].square().sum() + out["forces"].square().sum()
        loss.backward()
        missing = [
            name
            for name, p in model.multipoles.named_parameters()
            if p.grad is None or float(p.grad.abs().max()) == 0.0
        ]
        assert not missing, missing


# ====================================================================
class TestHeadsAndNames:
    HEADS = ("pt_head", "Default")

    def test_added_keys_follow_the_remove_pt_head_rule(self):
        model = multipole_model(heads=self.HEADS)
        sd = model.state_dict()
        for key in (k for k in sd if k.startswith("multipoles.")):
            if "readouts" in key:  # per-head copies: the energy readouts' layout
                twin = "readouts." + key.split("_readouts.", 1)[1]
                assert sd[twin].shape == sd[key].shape, key
            else:
                assert not any(
                    bad in key for bad in ("scale", "shift", "atomic_energies")
                ), key
        for name in ("lr_u_prefactor", "lr_kappa_prefactor", "lr_alpha_prefactor"):
            assert sd[name].dim() == 0

    def test_remove_pt_head_keeps_the_kept_heads_outputs(self):
        from mace_lr.register import remove_pt_head

        model = multipole_model(heads=self.HEADS)
        reduced = remove_pt_head(model, "Default")
        atoms = water_box(4, 6.0, 2)
        a = model(
            to_batch([atoms], heads=self.HEADS, head_names=["Default"]),
            compute_force=False,
        )
        b = reduced(to_batch([atoms]), compute_force=False)
        for key in (
            "energy",
            "dipoles",
            "kappa",
            "atomic_polarizability",
            "induced_charges",
        ):
            assert torch.allclose(a[key], b[key], atol=1e-12), key

    def test_a_changed_prefactor_is_refused_on_load(self):
        model = multipole_model()
        sd = model.state_dict()
        sd["lr_kappa_prefactor"] = sd["lr_kappa_prefactor"] * 2
        with pytest.raises(ValueError, match="lr_kappa_prefactor"):
            multipole_model().load_state_dict(sd)


class TestRefusals:
    def test_the_md_engine_names_the_calculator(self):
        from mace_lr.nvalchemi.model_api import EngineModel

        with pytest.raises(NotImplementedError, match="LongRangeCalculator"):
            EngineModel(multipole_model())

    def test_cueq_conversion_is_refused(self):
        from mace_lr import cueq

        with pytest.raises(NotImplementedError, match="dipoles or induced terms"):
            cueq._convert(multipole_model(), "cpu", 0)  # noqa: SLF001

    @pytest.mark.parametrize(
        "change,message",
        [
            ({"reciprocal": {"alpha": 0.5, "method": "ewald"}}, "method"),
            (
                {"induced_charge": {"neutral": True, "positive": False}},
                "positive: true",
            ),
            ({"induced_dipole": {"alpha_irreps": "0e+3o"}}, "alpha_irreps"),
            ({"dipole_net": {"dipole_scale": 0.0}}, "non-zero"),
        ],
    )
    def test_bad_settings_are_refused(self, change, message):
        from mace_lr.argcheck import LongRangeSettings

        block = {**multipole_lr(), **change}
        with pytest.raises(ValueError, match=message):
            LongRangeSettings.from_dict(block, r_max=4.0)

    def test_a_2e_polarizability_needs_l2_features(self):
        torch.manual_seed(0)
        config = base_config()
        config["hidden_irreps"] = o3.Irreps("8x0e+8x1o")
        with pytest.raises(ValueError, match="max_L >= 2"):
            MACELR(lr_arguments=multipole_lr(), **config)

    def test_settings_round_trip(self):
        from mace_lr.argcheck import LongRangeSettings

        settings = LongRangeSettings.from_dict(multipole_lr(neutral=False), r_max=4.0)
        again = LongRangeSettings.from_dict(settings.to_dict(), r_max=4.0)
        assert again.to_dict() == settings.to_dict()
        assert again.induced_charge.neutral is False
        assert again.induced_dipole.alpha_irreps == "0e+1o+2e"


class TestOptimizer:
    """MACE builds its optimizer from named submodules; an unlisted one never trains."""

    @staticmethod
    def args(**overrides):
        import argparse

        values = dict(
            lr=0.01,
            weight_decay=5e-7,
            amsgrad=True,
            beta=0.9,
            lr_params_factors="{}",
            freeze=None,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def test_the_multipoles_group_is_last_and_coverage_is_exact(self):
        from mace.tools import scripts_utils

        model = multipole_model()
        options = scripts_utils.get_params_options(self.args(), model)
        names = [g["name"] for g in options["params"]]
        assert names[-2:] == ["charge_readouts", "multipoles"]
        ids = [id(p) for g in options["params"] for p in g["params"]]
        assert len(ids) == len(set(ids))
        assert set(ids) == {id(p) for p in model.parameters()}
        options = scripts_utils.get_params_options(
            self.args(lr_params_factors='{"multipoles_lr_factor": 0.1}'), model
        )
        assert options["params"][-1]["lr"] == pytest.approx(0.001)

    def test_a_zero_factor_freezes_the_readouts_under_swa_too(self):
        """SWALR sets every group's learning rate to swa_lr, a 0 among them."""
        from mace.tools import scripts_utils
        from torch.optim.swa_utils import SWALR

        model = multipole_model()
        options = scripts_utils.get_params_options(
            self.args(lr_params_factors='{"multipoles_lr_factor": 0.0}'), model
        )
        assert options["params"][-1]["name"] == "multipoles"
        optimizer = torch.optim.Adam(**options)
        swa = SWALR(optimizer, swa_lr=1e-2, anneal_epochs=1)
        swa.step()
        assert optimizer.param_groups[-1]["lr"] > 0  # SWALR has unfrozen the group
        before = {n: p.detach().clone() for n, p in model.multipoles.named_parameters()}
        others = {
            n: p.detach().clone() for n, p in model.charge_readouts.named_parameters()
        }
        for _ in range(2):
            optimizer.zero_grad()
            out = model(
                to_batch([water_box(4, 6.0, 0)]), training=True, compute_force=True
            )
            (out["energy"].square().sum() + out["forces"].square().sum()).backward()
            optimizer.step()
            swa.step()
        for n, p in model.multipoles.named_parameters():
            assert torch.equal(p, before[n]), n
        assert any(
            not torch.equal(p, others[n])
            for n, p in model.charge_readouts.named_parameters()
        )

    def test_a_nonzero_factor_unfreezes_them_again(self):
        """A model frozen once must not stay frozen silently."""
        from mace.tools import scripts_utils

        model = multipole_model()
        scripts_utils.get_params_options(
            self.args(lr_params_factors='{"multipoles_lr_factor": 0.0}'), model
        )
        assert not any(p.requires_grad for p in model.multipoles.parameters())
        scripts_utils.get_params_options(self.args(), model)
        assert all(p.requires_grad for p in model.multipoles.parameters())

    def test_one_optimizer_step_moves_every_multipole_readout(self):
        from mace.tools import scripts_utils

        model = multipole_model()
        optimizer = torch.optim.Adam(
            **scripts_utils.get_params_options(self.args(), model)
        )
        before = {n: p.detach().clone() for n, p in model.multipoles.named_parameters()}
        out = model(to_batch([water_box(4, 6.0, 0)]), training=True, compute_force=True)
        (out["energy"].square().sum() + out["forces"].square().sum()).backward()
        optimizer.step()
        unchanged = [
            n
            for n, p in model.multipoles.named_parameters()
            if torch.equal(p, before[n])
        ]
        assert not unchanged, unchanged

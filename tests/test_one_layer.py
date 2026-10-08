"""One interaction layer (roadmap Phase A.1): what a strictly local MACELR needs.

mace-torch 0.3.15 stores ``MLP_irreps = 1`` (an int) in the config of every
one-layer model, so ``remove_pt_head`` crashes on every one-layer multi-head
model (``model_config["MLP_irreps"].count((0, 1))``). The vendored
``extract_config_mace_model`` stores a real Irreps instead, whose scalar count
is the per-head width of the only MLP a one-layer MACELR can have: an ``mlp``
charge head (``remove_pt_head`` re-slices ``linear_1`` with that width).
``use_last_readout_only`` with one layer builds a model with no readouts at
all; MACELR, ``energy_mlp_width`` and the CLI refuse it.
"""

from __future__ import annotations

import argparse

import pytest
import torch
from e3nn import o3
from mace.tools import scripts_utils
from mace.tools.scripts_utils import remove_pt_head

from mace_lr.fitting.charge import energy_mlp_width
from mace_lr.model import MACELR
from tests.model_utils import (
    REFERENCE_LR,
    base_config,
    make_model,
    make_short_range_model,
    rocksalt,
    to_batch,
    water_box,
)

HEADS = ("pt_head", "Default")
COPY = {"type": "copy_readouts"}
# last width 12 != the 16x0e energy MLP of base_config: the slicing width must
# come from the charge head, not from MACE's MLP_irreps
MLP = {"type": "mlp", "neuron": [16, 12]}


def _lr(charge_net):
    return {
        "charge_net": charge_net,
        "reciprocal": {"alpha": 0.5, "method": "reference"},
        "heads_enabled": {"pt_head": False},
    }


class TestExtractConfig:
    @pytest.mark.parametrize(
        "charge_net, width", [(COPY, 1), (MLP, 12)], ids=["copy_readouts", "mlp"]
    )
    def test_one_layer_mlp_irreps_is_a_real_irreps(self, charge_net, width):
        model = make_model(
            lr_arguments=_lr(charge_net), heads=HEADS, num_interactions=1
        )
        config = scripts_utils.extract_config_mace_model(model)
        assert isinstance(config["MLP_irreps"], o3.Irreps)
        assert config["MLP_irreps"].count((0, 1)) == width
        assert config["gate"] is None and config["num_interactions"] == 1
        rebuilt = MACELR(**config)
        rebuilt.load_state_dict(model.state_dict())
        data = to_batch([water_box(4, 6.0, 0)], heads=HEADS, head_names=["Default"])
        a = model(data, compute_force=True)
        b = rebuilt(data, compute_force=True)
        for key in ("energy", "forces", "charges"):
            assert float((a[key] - b[key]).abs().max()) <= 1e-12, key

    def test_two_layer_config_is_unchanged(self):
        model = make_model(heads=HEADS)
        config = scripts_utils.extract_config_mace_model(model)
        assert config["MLP_irreps"] == o3.Irreps("16x0e")  # per head
        assert config["gate"] is not None

    def test_stock_one_layer_model_keeps_the_upstream_defect(self):
        """Pin: stock models go through the original, whose int crashes remove_pt_head."""
        plain = make_short_range_model(heads=HEADS, num_interactions=1)
        config = scripts_utils.extract_config_mace_model(plain)
        assert config["MLP_irreps"] == 1
        with pytest.raises(AttributeError):
            remove_pt_head(plain, "Default")


class TestRemovePtHead:
    @pytest.mark.parametrize("charge_net", [COPY, MLP], ids=["copy_readouts", "mlp"])
    def test_one_layer_two_heads_reduce_to_one(self, device, charge_net):
        model = make_model(
            lr_arguments=_lr(charge_net), heads=HEADS, num_interactions=1, device=device
        )
        frames = [water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)]
        data_two = to_batch(
            frames, heads=HEADS, head_names=["Default", "Default"], device=device
        )
        out = model(data_two, compute_force=True)
        with pytest.warns(UserWarning, match="does not have"):
            single = remove_pt_head(model, "Default").to(device)  # MACE rebuilds on CPU
        assert isinstance(single, MACELR) and single.heads == ["Default"]
        assert int(single.num_interactions.item()) == 1
        assert len(single.readouts) == 1 and len(single.charge_readouts) == 1
        data_one = to_batch(frames, heads=("Default",), device=device)
        out1 = single(data_one, compute_force=True)
        for key in ("energy", "forces", "charges"):
            assert float((out1[key] - out[key]).abs().max()) <= 1e-10, key


class TestUseLastReadoutOnly:
    def test_macelr_refuses_one_layer_with_no_readouts(self):
        with pytest.raises(ValueError, match="use_last_readout_only"):
            MACELR(
                lr_arguments=REFERENCE_LR,
                **base_config(num_interactions=1, use_last_readout_only=True),
            )

    def test_energy_mlp_width_refuses_an_empty_readout_list(self):
        with pytest.raises(ValueError, match="no energy readouts"):
            energy_mlp_width(torch.nn.ModuleList(), 1)

    def test_cli_refuses_the_flag_for_every_model(self):
        from mace_lr.cli.run_train import prepare_args

        args = argparse.Namespace(
            use_last_readout_only=True,
            num_interactions=1,
            model="ScaleShiftMACE",
            lr_arguments=None,
        )
        with pytest.raises(ValueError, match="use_last_readout_only"):
            prepare_args(args)

    def test_two_layers_with_the_flag_still_build(self):
        model = make_model(num_interactions=2, use_last_readout_only=True)
        assert len(model.readouts) == 1 and len(model.charge_readouts) == 1
        data = to_batch([water_box(4, 6.0, 0)])
        out = model(data, compute_force=True)
        assert torch.isfinite(out["energy"]).all()


class TestOneLayerModel:
    def test_one_layer_copy_head_is_linear_in_the_invariants(self):
        """With one layer the copied readout is a LinearReadoutBlock (the roadmap's reason to also train an mlp head)."""
        from mace.modules.blocks import LinearReadoutBlock, NonLinearReadoutBlock

        copy = make_model(num_interactions=1)
        assert isinstance(copy.charge_readouts[0], LinearReadoutBlock)
        mlp = make_model(lr_arguments=_lr(MLP), num_interactions=1)
        assert isinstance(mlp.charge_readouts[0], NonLinearReadoutBlock)
        assert mlp.charge_readouts[0].hidden_irreps == o3.Irreps("12x0e")

    def test_one_layer_forward_and_forces_are_finite(self, device):
        model = make_model(num_interactions=1, device=device)
        data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
        out = model(data, compute_force=True, compute_stress=True)
        for key in ("energy", "forces", "stress", "charges", "energy_long_range"):
            assert torch.isfinite(out[key]).all(), key

    def test_max_l_is_a_no_op_at_one_layer(self):
        """MACE reduces hidden_irreps to its scalar block when num_interactions == 1."""
        counts = {
            max_l: sum(
                p.numel()
                for p in make_model(num_interactions=1, max_L=max_l).parameters()
            )
            for max_l in (0, 1)
        }
        assert counts[0] == counts[1]
        two = {
            max_l: sum(
                p.numel()
                for p in make_model(num_interactions=2, max_L=max_l).parameters()
            )
            for max_l in (0, 1)
        }
        assert two[0] < two[1]

"""Foundation fine-tuning carries the charge head over (roadmap B.5).

MACE transfers the energy readouts of a single-head foundation into every
head of the new model (``--foundation_filter_elements``); the patched
``load_foundations_elements`` does the same for ``charge_readouts``. A
one-head foundation expanded to two heads predicts the foundation's charges
on every head, also across a change of ``charge_scale``.
"""

from __future__ import annotations

import pytest
import torch
from mace.tools import AtomicNumberTable, model_script_utils

from mace_lr import register
from tests.model_utils import Z_TABLE, make_model, to_batch, water_box

HEADS = ("pt_head", "ft")


def _lr(charge_net):
    return {
        "charge_net": charge_net,
        "reciprocal": {"alpha": 0.5, "method": "reference", "accuracy": 1e-9},
        "heads_enabled": {"pt_head": True},
    }


@pytest.mark.parametrize(
    "charge_net, new_scale",
    [
        ({"type": "copy_readouts"}, 0.1),
        ({"type": "copy_readouts"}, 0.01),
        ({"type": "mlp", "neuron": [16]}, 0.1),
    ],
    ids=["copy", "copy-rescaled", "mlp"],
)
def test_one_head_foundation_into_two_heads(charge_net, new_scale):
    foundation = make_model(lr_arguments=_lr(charge_net), seed=1)
    model = make_model(
        lr_arguments=_lr({**charge_net, "charge_scale": new_scale}), heads=HEADS, seed=2
    )
    table = AtomicNumberTable(list(Z_TABLE.zs))
    assert (
        model_script_utils.load_foundations_elements
        is register.load_foundations_elements
    )
    model = model_script_utils.load_foundations_elements(
        model, foundation, table, load_readout=True, max_L=1
    )
    frames = [water_box(4, 6.0, 0), water_box(3, 6.0, 5)]
    ref = foundation(to_batch(frames), compute_force=False)["charges_raw"]
    for head in HEADS:
        out = model(
            to_batch(frames, heads=HEADS, head_names=[head] * 2), compute_force=False
        )
        torch.testing.assert_close(out["charges_raw"], ref, rtol=1e-10, atol=1e-12)


def test_no_readout_transfer_leaves_the_head_fresh():
    foundation = make_model(lr_arguments=_lr({"type": "copy_readouts"}), seed=1)
    model = make_model(lr_arguments=_lr({"type": "copy_readouts"}), heads=HEADS, seed=2)
    before = {k: v.clone() for k, v in model.charge_readouts.state_dict().items()}
    model = model_script_utils.load_foundations_elements(
        model,
        foundation,
        AtomicNumberTable(list(Z_TABLE.zs)),
        load_readout=False,
        max_L=1,
    )
    for k, v in model.charge_readouts.state_dict().items():
        assert torch.equal(v, before[k]), k


def test_mismatched_heads_are_left_alone(caplog):
    foundation = make_model(lr_arguments=_lr({"type": "mlp", "neuron": [16]}), seed=1)
    model = make_model(lr_arguments=_lr({"type": "copy_readouts"}), heads=HEADS, seed=2)
    before = {k: v.clone() for k, v in model.charge_readouts.state_dict().items()}
    model = model_script_utils.load_foundations_elements(
        model,
        foundation,
        AtomicNumberTable(list(Z_TABLE.zs)),
        load_readout=True,
        max_L=1,
    )
    assert "does not match" in caplog.text
    for k, v in model.charge_readouts.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert model.readouts is not model.charge_readouts

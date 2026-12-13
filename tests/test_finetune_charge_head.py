"""Foundation fine-tuning carries the charge head over.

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

from mace_er import register
from tests.model_utils import (
    Z_TABLE,
    lr_args,
    make_model,
    make_short_range_model,
    to_batch,
    water_box,
)

HEADS = ("pt_head", "ft")


def _lr(charge_net):
    return lr_args(charge_net, heads_enabled={"pt_head": True})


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


TWO = ("a", "b")


def _two_head(seed, charge_net=None, **overrides):
    net = {"type": "copy_readouts"} if charge_net is None else charge_net
    return make_model(lr_arguments=_lr(net), heads=TWO, seed=seed, **overrides)


def _per_head(model, frames, head):
    return model(
        to_batch(frames, heads=TWO, head_names=[head] * len(frames)),
        compute_force=False,
    )


@pytest.mark.parametrize(
    "charge_net, new_scale",
    [({"type": "copy_readouts"}, 0.1), ({"type": "mlp", "neuron": [16]}, 0.01)],
)
def test_same_heads_foundation_keeps_every_head(charge_net, new_scale):
    """``foundation_head: all``: a two-head MACEER foundation into a model with
    the same heads reproduces every head's charges and energies."""
    foundation = make_model(lr_arguments=_lr(charge_net), heads=TWO, seed=1)
    model = make_model(
        lr_arguments=_lr({**charge_net, "charge_scale": new_scale}), heads=TWO, seed=2
    )
    table = AtomicNumberTable(list(Z_TABLE.zs))
    assert register.remove_pt_head(foundation, register.KEEP_ALL_HEADS) is foundation
    model = model_script_utils.load_foundations_elements(
        model, foundation, table, load_readout=True, max_L=1
    )
    frames = [water_box(4, 6.0, 0), water_box(3, 6.0, 5)]
    for head in TWO:
        ref, out = _per_head(foundation, frames, head), _per_head(model, frames, head)
        torch.testing.assert_close(
            out["charges_raw"], ref["charges_raw"], rtol=1e-10, atol=1e-12
        )
        torch.testing.assert_close(out["energy"], ref["energy"], rtol=1e-10, atol=1e-9)
    torch.testing.assert_close(model.scale_shift.scale, foundation.scale_shift.scale)
    torch.testing.assert_close(model.scale_shift.shift, foundation.scale_shift.shift)


def test_same_heads_short_range_foundation_keeps_both_readouts():
    """The curriculum's second stage: a two-head ScaleShiftMACE foundation gives
    the two-head MACEER its readouts, scale and shift per head; the charge
    head starts fresh."""
    foundation = make_short_range_model(heads=TWO, seed=1)
    model = _two_head(seed=2)
    table = AtomicNumberTable(list(Z_TABLE.zs))
    fresh = {k: v.clone() for k, v in model.charge_readouts.state_dict().items()}
    model = model_script_utils.load_foundations_elements(
        model, foundation, table, load_readout=True, max_L=1
    )
    ours, theirs = model.state_dict(), foundation.state_dict()
    shared = [k for k in theirs if k.startswith(("readouts.", "scale_shift."))]
    assert shared and all(torch.equal(ours[k], theirs[k]) for k in shared)
    assert all(
        torch.equal(v, fresh[k]) for k, v in model.charge_readouts.state_dict().items()
    )
    frames = [water_box(4, 6.0, 0)]
    for head in TWO:
        out = _per_head(model, frames, head)
        ref = foundation(
            to_batch(frames, heads=TWO, head_names=[head]), compute_force=False
        )
        torch.testing.assert_close(
            out["energy_short_range"], ref["energy"], rtol=1e-10, atol=1e-9
        )


def test_a_multi_head_foundation_with_other_heads_is_refused():
    foundation = make_short_range_model(heads=TWO, seed=1)
    model = make_model(lr_arguments=_lr({"type": "copy_readouts"}), heads=("a", "c"))
    with pytest.raises(ValueError, match="foundation_head: all"):
        model_script_utils.load_foundations_elements(
            model, foundation, AtomicNumberTable(list(Z_TABLE.zs)), load_readout=True, max_L=1
        )  # fmt: skip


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

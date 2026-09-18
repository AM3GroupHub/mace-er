"""The state-dict naming rule MACE's ``remove_pt_head`` imposes (PLAN.md 3.3).

``remove_pt_head`` slices every key containing ``atomic_energies``, ``scale``
or ``shift`` as ``param[head:head+1]``, reshapes every ``embedding_readout.linear``
and ``readouts`` key per head, and copies the rest. So the keys MACELR adds
must avoid those substrings unless they have the per-head readout layout.
"""

from __future__ import annotations

import torch

from tests.model_utils import make_model, make_short_range_model

FORBIDDEN = ("atomic_energies", "scale", "shift", "embedding_readout.linear")


def _added_keys(model, heads):
    plain = make_short_range_model(heads=heads).state_dict()
    return sorted(set(model.state_dict()) - set(plain))


def test_added_keys_are_exactly_the_charge_head_and_two_buffers():
    for heads in (("Default",), ("pt_head", "Default")):
        model = make_model(heads=heads)
        added = _added_keys(model, heads)
        expected = sorted(
            [f"charge_readouts.{k}" for k in model.charge_readouts.state_dict()]
            + ["lr_alpha", "lr_q_prefactor"]
        )
        assert added == expected
        assert "lr_head_enabled" not in model.state_dict()  # derived, non-persistent


def test_added_keys_avoid_remove_pt_head_substrings():
    model = make_model(heads=("pt_head", "Default"))
    for key in _added_keys(model, ("pt_head", "Default")):
        if "readouts" in key:
            continue
        assert not any(bad in key for bad in FORBIDDEN), key
        assert (
            model.state_dict()[key].dim() == 0
        )  # 0-d buffers survive param[h:h+1]? no -- they never see it


def test_readouts_keys_have_the_per_head_layout():
    heads = ("pt_head", "Default")
    model = make_model(heads=heads)
    sd = model.state_dict()
    for key, value in sd.items():
        if key.startswith("charge_readouts."):
            twin = "readouts." + key[len("charge_readouts.") :]
            assert twin in sd, key
            assert sd[twin].shape == value.shape, key
            assert value.shape[0] % len(heads) == 0


def test_buffers_are_zero_dimensional_and_named_safely():
    model = make_model()
    assert model.lr_alpha.dim() == 0 and model.lr_q_prefactor.dim() == 0
    assert model.lr_alpha.dtype == torch.float64
    for name in ("lr_alpha", "lr_q_prefactor"):
        assert not any(bad in name for bad in FORBIDDEN)

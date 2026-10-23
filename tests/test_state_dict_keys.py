"""The state-dict naming rule MACE's ``remove_pt_head`` imposes.

``remove_pt_head`` slices every key containing ``atomic_energies``, ``scale``
or ``shift`` as ``param[head:head+1]``, reshapes every ``embedding_readout.linear``
and ``readouts`` key per head, and copies the rest. So the keys MACELR adds
must avoid those substrings unless they have the per-head readout layout.
"""

from __future__ import annotations

import torch

from tests.model_utils import make_model, make_short_range_model

FORBIDDEN = ("atomic_energies", "scale", "shift", "embedding_readout.linear")


def _added_keys(model, heads, local=False):
    plain = make_short_range_model(heads=heads, local=local).state_dict()
    return sorted(set(model.state_dict()) - set(plain))


def test_added_keys_are_exactly_the_charge_head_and_four_buffers():
    for heads, local in (
        (("Default",), False),
        (("pt_head", "Default"), False),
        (("pt_head", "Default"), True),
    ):
        model = make_model(heads=heads, local=local)
        added = _added_keys(model, heads, local)
        expected = sorted(
            [f"charge_readouts.{k}" for k in model.charge_readouts.state_dict()]
            + ["lr_alpha", "lr_q_prefactor", "lr_charge_envelope", "lr_covalent_radii"]
        )
        assert added == expected
        assert "lr_head_enabled" not in model.state_dict()  # derived, non-persistent


def test_added_keys_avoid_remove_pt_head_substrings():
    model = make_model(heads=("pt_head", "Default"))
    for key in _added_keys(model, ("pt_head", "Default")):
        if "readouts" in key:
            continue
        assert not any(bad in key for bad in FORBIDDEN), key
        # keys outside the substrings are copied whole, whatever their shape
        # (the envelope window and the covalent-radii table are vectors)
        if key in ("lr_charge_envelope", "lr_covalent_radii"):
            continue
        assert model.state_dict()[key].dim() == 0, key


def test_local_block_keys_avoid_remove_pt_head_substrings():
    """The block's tensors are copied whole by ``remove_pt_head`` and decay-split by name."""
    model = make_model(heads=("pt_head", "Default"), local=True)
    keys = [k for k in model.state_dict() if k.startswith("interactions.1.")]
    assert keys
    for key in keys:
        assert not any(bad in key for bad in FORBIDDEN + ("readouts",)), key
    names = {k.split(".")[2] for k in keys}
    assert "linear" in names and "ylm_block" in names
    assert not any(n.endswith("linear") and n != "linear" for n in names)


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

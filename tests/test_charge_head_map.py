"""``charge_head_map`` (roadmap B.3; deepmd-lr ``charge_same_as``).

A head mapped to an owner computes its charges with the owner's charge head:
two label sources (``dft``, ``mace``) share one charge model while keeping
their own energy readouts, E0 and scale/shift. Pinned: identical charges on
identical frames whatever the head, the owner's head is what trains, the
reduction to one head with ``remove_pt_head`` keeps the owner's charges, the
setting round-trips and malformed maps are refused.
"""

from __future__ import annotations

import pytest
import torch
from mace.tools import scripts_utils

from mace_lr import register
from mace_lr.argcheck import LongRangeSettings
from mace_lr.model import MACELR
from tests.model_utils import make_model, rocksalt, to_batch, water_box

HEADS = ("dft", "mace")
LR = {"reciprocal": {"alpha": 0.5, "method": "reference", "accuracy": 1e-9}}
COPY = {"type": "copy_readouts"}
MLP = {"type": "mlp", "neuron": [16]}


def _model(charge_net=COPY, mapping=None, device="cpu"):
    lr = {**LR, "charge_net": charge_net}
    if mapping is not None:
        lr["charge_head_map"] = mapping
    return make_model(lr_arguments=lr, heads=HEADS, device=device)


def _frames():
    return [water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)]


def _out(model, head, device="cpu"):
    data = to_batch(_frames(), heads=HEADS, head_names=[head, head], device=device)
    return model(data, compute_force=True)


@pytest.mark.parametrize("charge_net", [COPY, MLP], ids=["copy_readouts", "mlp"])
def test_a_mapped_head_uses_the_owners_charges(device, charge_net):
    model = _model(charge_net, {"mace": "dft"}, device)
    a, b = _out(model, "dft", device), _out(model, "mace", device)
    torch.testing.assert_close(a["charges"], b["charges"], rtol=0, atol=1e-12)
    assert float((a["energy"] - b["energy"]).abs().max()) > 1e-6  # own energy readouts
    plain = _model(charge_net, None, device)
    c = _out(plain, "mace", device)
    assert float((c["charges"] - a["charges"]).abs().max()) > 1e-8  # unmapped: own head


def test_the_owners_charge_head_is_what_trains():
    model = _model(MLP, {"mace": "dft"})
    data = to_batch(_frames(), heads=HEADS, head_names=["mace", "mace"])
    out = model(data, training=True, compute_force=True)
    (out["forces"] ** 2).sum().backward()
    w2 = model.charge_readouts[0].linear_2.weight.grad.reshape(2, -1, 2)
    assert float(w2[0, :, 0].abs().sum()) > 0  # dft's block
    assert float(w2[1, :, 1].abs().sum()) == 0  # mace's own block is unused


@pytest.mark.parametrize("charge_net", [COPY, MLP], ids=["copy_readouts", "mlp"])
def test_remove_pt_head_keeps_the_owners_charges(charge_net):
    model = _model(charge_net, {"mace": "dft"})
    ref = _out(model, "mace")
    with pytest.warns(UserWarning, match="charge_head_map"):
        single = scripts_utils.remove_pt_head(model, "mace")
    assert isinstance(single, MACELR) and single.heads == ["mace"]
    assert single.lr_settings.charge_head_map == {}
    out = single(to_batch(_frames(), heads=("mace",)), compute_force=True)
    for key in ("charges", "energy", "forces"):
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10)
    owner = scripts_utils.remove_pt_head(model, "dft")
    torch.testing.assert_close(
        owner(to_batch(_frames(), heads=("dft",)), compute_force=False)["charges"],
        ref["charges"],
        rtol=0,
        atol=1e-10,
    )


def test_round_trip_and_buffers():
    model = _model(COPY, {"mace": "dft"})
    assert model.lr_charge_head_index.tolist() == [0, 0]
    assert "lr_charge_head_index" not in model.state_dict()
    config = scripts_utils.extract_config_mace_model(model)
    assert config["lr_arguments"]["charge_head_map"] == {"mace": "dft"}
    rebuilt = MACELR(**config)
    rebuilt.load_state_dict(model.state_dict())
    torch.testing.assert_close(
        _out(rebuilt, "mace")["charges"],
        _out(model, "mace")["charges"],
        rtol=0,
        atol=1e-12,
    )


def test_validation():
    for bad in ({"mace": 1}, {"a": "b", "b": "c"}):
        with pytest.raises(ValueError, match="charge_head_map"):
            LongRangeSettings.from_dict({**LR, "charge_head_map": bad}, r_max=4.0)
    s = LongRangeSettings.from_dict(
        {**LR, "charge_head_map": {"dft": "dft"}}, r_max=4.0
    )
    assert s.charge_head_map == {}
    with pytest.warns(UserWarning, match="dropped"):
        s = LongRangeSettings.from_dict(
            {**LR, "charge_head_map": {"mace": "dft", "x": "dft"}},
            r_max=4.0,
            heads=list(HEADS),
        )
    assert s.charge_head_map == {"mace": "dft"}


def test_select_head_and_run_train_are_rebound():
    register.install_cli()
    import importlib

    for name in ("mace.cli.select_head", "mace.cli.run_train"):
        assert importlib.import_module(name).remove_pt_head is register.remove_pt_head
    assert scripts_utils.remove_pt_head is register.remove_pt_head

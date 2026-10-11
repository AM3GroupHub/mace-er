"""The charge head's output activation: ``charge_net.bound`` (linear, tanh, asinh)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from mace.tools import scripts_utils

from mace_lr.argcheck import ChargeNetSettings
from mace_lr.fitting.charge import bound_charges
from mace_lr.io import load_model
from mace_lr.model import MACELR
from tests.model_utils import (
    REFERENCE_LR,
    fd_forces,
    make_model,
    rocksalt,
    to_batch,
    water_box,
)

BOUNDS = ["tanh", "asinh"]


def lr(bound, scale=3.0, charge_scale=0.1):
    return {
        "charge_net": {"type": "mlp", "neuron": [16], "charge_scale": charge_scale, "bound": bound, "bound_scale": scale},
        "reciprocal": dict(REFERENCE_LR["reciprocal"]),
    }  # fmt: skip


def test_settings_round_trip_and_validation():
    s = ChargeNetSettings.from_dict(
        {"type": "mlp", "neuron": [16], "bound": "tanh", "bound_scale": 2}
    )
    assert s.bound == "tanh" and s.bound_scale == 2.0
    assert s.to_dict()["bound"] == "tanh" and s.to_dict()["bound_scale"] == 2.0
    assert (
        "bound" not in ChargeNetSettings.from_dict({"type": "copy_readouts"}).to_dict()
    )
    with pytest.raises(ValueError, match="bound must be one of"):
        ChargeNetSettings.from_dict({"bound": "clip"})
    with pytest.raises(ValueError, match="bound_scale"):
        ChargeNetSettings.from_dict({"bound": "tanh", "bound_scale": 0})


def test_activations_slope_one_and_limits():
    x = torch.linspace(-20, 20, 401, dtype=torch.float64)
    t, a = bound_charges(x, "tanh", 3.0), bound_charges(x, "asinh", 3.0)
    assert torch.equal(bound_charges(x, "linear", 3.0), x)
    assert float(t.abs().max()) < 3.0 and float(a.abs().max()) < float(x.abs().max())
    small = torch.tensor([1e-3], dtype=torch.float64)
    for kind in BOUNDS:
        assert float(bound_charges(small, kind, 3.0)) == pytest.approx(1e-3, rel=1e-6)
    assert torch.all(torch.diff(t) > 0) and torch.all(torch.diff(a) > 0)  # monotone
    # asinh is unbounded but logarithmic
    assert (
        float(bound_charges(torch.tensor([300.0], dtype=torch.float64), "asinh", 3.0))
        < 20
    )


@pytest.mark.parametrize("bound", BOUNDS)
def test_bounded_heads_in_forward_and_forward_graph(bound, device):
    # a large charge_scale drives the head far beyond q_s: tanh must saturate
    model = make_model(
        lr_arguments=lr(bound, scale=1.0, charge_scale=50.0), device=device
    )
    data = to_batch([water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)], device=device)
    out = model(data, compute_force=True, compute_stress=True)
    raw = out["charges_raw"]
    if bound == "tanh":
        assert float(raw.abs().max()) < 1.0
    assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all()
    # the exact projection survives the activation
    sums = torch.zeros(2, dtype=raw.dtype, device=device).index_add_(
        0, data["batch"], out["charges"]
    )
    assert torch.allclose(
        sums, data["total_charge"].reshape(-1).to(raw.dtype), atol=1e-12
    )
    # the engine's path gives the same raw charges
    graph = model.forward_graph(
        data["node_attrs"], data["edge_index"],
        data["positions"][data["edge_index"][1]] - data["positions"][data["edge_index"][0]] + data["shifts"],
    )  # fmt: skip
    assert torch.allclose(graph["charges_raw"], raw, atol=1e-12)


@pytest.mark.parametrize("bound", BOUNDS)
def test_forces_are_the_gradient(bound, device):
    model = make_model(
        lr_arguments=lr(bound, scale=0.3, charge_scale=5.0), device=device
    )
    data = to_batch([water_box(4, 6.0, 0)], device=device)
    out = model(data, compute_force=True)
    fd = fd_forces(model, data)
    assert float((out["forces"] - fd).abs().max()) < 2e-6


def test_state_dict_and_config_round_trip(device, tmp_path):
    model = make_model(lr_arguments=lr("tanh"), device=device)
    assert "lr_charge_bound_scale" in model.state_dict()
    assert "lr_charge_bound_scale" not in make_model(device=device).state_dict()
    config = scripts_utils.extract_config_mace_model(model)
    assert config["lr_arguments"]["charge_net"]["bound"] == "tanh"
    rebuilt = MACELR(**config).to(device)
    rebuilt.load_state_dict(model.state_dict())
    data = to_batch([water_box(4, 6.0, 0)], device=device)
    assert torch.allclose(rebuilt(data)["charges"], model(data)["charges"], atol=1e-12)
    with pytest.raises(ValueError, match="bound_scale"):
        other = MACELR(**{**config, "lr_arguments": lr("tanh", scale=2.0)}).to(device)
        other.load_state_dict(model.state_dict())
    with pytest.raises(RuntimeError):  # linear <-> bounded refuse to cross-load
        make_model(device=device).load_state_dict(model.state_dict())
    # old pickles (no attribute) stay linear
    plain = make_model(device=device)
    del plain.charge_bound
    torch.save(plain, tmp_path / "old.model")
    assert (
        "charge_bound"
        not in load_model(tmp_path / "old.model", device=device).lr_arguments[
            "charge_net"
        ]
    )
    assert "charge_bound" in repr(model.extra_repr()) or "tanh" in model.extra_repr()


def test_engine_matches_the_batched_model_with_a_bound():
    from mace.tools import AtomicNumberTable

    from mace_lr.nvalchemi import DistributedEvaluator
    from tests.engine_fixture import DEVICE, LONG_RANGE, atoms_of, build, frame

    args = {
        **LONG_RANGE,
        "charge_net": {
            **LONG_RANGE["charge_net"],
            "bound": "tanh",
            "bound_scale": 0.5,
            "charge_scale": 5.0,
        },
    }
    model = build(lr_arguments=args)
    coord, atype, cell = frame()
    data = to_batch(
        [atoms_of(coord, atype, cell)],
        r_max=6.0,
        device=DEVICE,
        z_table=AtomicNumberTable([1, 8]),
    )
    ref = model(data, compute_force=True)
    assert float(ref["charges_raw"].abs().max()) < 0.5
    ev = DistributedEvaluator(
        model,
        atype[0].cpu().numpy(),
        cell[0].cpu().numpy(),
        devices=[DEVICE],
        memory_headroom=None,
        compute_born=True,
        charge_sign=1.0,
    )
    energy, forces = ev(coord[0])
    assert energy == pytest.approx(ref["energy"].item(), abs=1e-9)
    torch.testing.assert_close(forces, ref["forces"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        ev.results["charge"], ref["charges"].detach().cpu().numpy(), atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(ev.results["born_charge"]).sum(0), np.zeros((3, 3)), atol=1e-10
    )

"""The charge head's short-contact envelope: ``charge_net.envelope`` = [x_lo, x_hi]."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from mace.tools import scripts_utils

from mace_lr.argcheck import ChargeNetSettings
from mace_lr.fitting.charge import charge_envelope
from mace_lr.io import load_model
from mace_lr.model import MACELR
from tests.model_utils import (
    REFERENCE_LR,
    fd_forces,
    make_model,
    to_batch,
    water_box,
)


def lr(envelope=(0.5, 0.8), charge_scale=0.1, **charge_net):
    return {
        "charge_net": {"type": "mlp", "neuron": [16], "charge_scale": charge_scale, "envelope": None if envelope is None else list(envelope), **charge_net},
        "reciprocal": dict(REFERENCE_LR["reciprocal"]),
    }  # fmt: skip


def edges_of(data):
    pos, ei = data["positions"], data["edge_index"]
    lengths = torch.linalg.vector_norm(
        pos[ei[1]] - pos[ei[0]] + data["shifts"], dim=1, keepdim=True
    )
    return lengths, data["node_attrs"], ei


def compress(atoms, r, which=0):
    """The ``which``-th O-H bond of the box set to ``r`` A (H moved)."""
    atoms = atoms.copy()
    sym = atoms.get_chemical_symbols()
    o = [i for i, s in enumerate(sym) if s == "O"][which]
    h = o + 1
    v = atoms.get_distance(o, h, mic=True, vector=True)
    atoms.positions[h] = atoms.positions[o] + v / np.linalg.norm(v) * r
    return atoms, o, h


def test_settings_round_trip_and_validation():
    assert ChargeNetSettings.from_dict({}).envelope == [0.5, 0.8]  # the default
    s = ChargeNetSettings.from_dict(
        {"type": "mlp", "neuron": [16], "envelope": [0.6, 0.9]}
    )
    assert s.envelope == [0.6, 0.9]
    assert s.to_dict()["envelope"] == [0.6, 0.9]
    off = ChargeNetSettings.from_dict({"envelope": None})
    assert off.envelope is None and off.to_dict()["envelope"] is None
    assert ChargeNetSettings.from_dict(off.to_dict()).envelope is None
    for bad in ([0.8, 0.5], [0.5], [-0.1, 0.5], "0.5,0.8", [0.5, float("nan")]):
        with pytest.raises(ValueError, match="envelope"):
            ChargeNetSettings.from_dict({"envelope": bad})


def test_envelope_function_limits_and_smoothness():
    # one edge each way between two H atoms (R = 0.31 A), x = r / 0.62
    import ase.data

    radii = torch.tensor(ase.data.covalent_radii, dtype=torch.float64)
    numbers = torch.tensor([1, 8])
    node_attrs = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float64)
    ei = torch.tensor([[0, 1], [1, 0]])
    bounds = torch.tensor([0.5, 0.8], dtype=torch.float64)

    def w(r):
        lengths = torch.full((2, 1), r, dtype=torch.float64, requires_grad=True)
        out = charge_envelope(lengths, node_attrs, ei, numbers, radii, bounds, 2)
        (g,) = torch.autograd.grad(out.sum(), lengths)
        return out, g

    out, g = w(0.62 * 0.9)
    assert torch.equal(out, torch.ones(2, dtype=torch.float64)) and torch.equal(
        g, torch.zeros_like(g)
    )
    out, g = w(0.62 * 0.3)
    assert (
        float(out.max()) < 1e-300
        and torch.isfinite(g).all()
        and torch.equal(g, torch.zeros_like(g))
    )
    out, g = w(0.62 * 0.65)
    assert 0.0 < float(out[0]) < 1.0 and float(g[0]) > 0.0  # rising with the distance
    # C2 step: value, slope and curvature vanish at both ends
    t = torch.linspace(0, 1, 5, dtype=torch.float64)
    s = t**3 * (t * (6 * t - 15) + 10)
    assert torch.allclose(s[[0, -1]], torch.tensor([0.0, 1.0], dtype=torch.float64))
    # a second contact multiplies: two half-switched edges give the product
    lengths = torch.full((2, 1), 0.62 * 0.65, dtype=torch.float64)
    ei3 = torch.tensor([[0, 1, 2, 0], [1, 0, 0, 2]])
    node3 = torch.tensor([[1.0, 0.0]] * 3, dtype=torch.float64)
    lengths3 = torch.full((4, 1), 0.62 * 0.65, dtype=torch.float64)
    w3 = charge_envelope(lengths3, node3, ei3, numbers, radii, bounds, 3)
    w1 = charge_envelope(lengths, node_attrs, ei, numbers, radii, bounds, 2)
    assert float(w3[0]) == pytest.approx(float(w1[0]) ** 2, rel=1e-12)


def test_envelope_zero_and_boundary_derivatives(device, dtype):
    import ase.data

    radii = torch.tensor(ase.data.covalent_radii, dtype=dtype, device=device)
    numbers = torch.tensor([1], device=device)
    attrs = torch.ones(3, 1, dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 2, 0], [1, 0, 0, 2]], device=device)
    bounds = torch.tensor([0.5, 0.8], dtype=dtype, device=device)
    for contact in (0.3, 0.5, 0.65, 0.8, 1.0):
        lengths = (
            torch.tensor([contact, contact, 0.65, 0.65], dtype=dtype, device=device)
            .mul(2 * radii[1])
            .requires_grad_()
        )
        w = charge_envelope(lengths, attrs, edges, numbers, radii, bounds, 3)
        assert bool(((w >= 0) & (w <= 1)).all())
        (g,) = torch.autograd.grad(w[:2].sum(), lengths, create_graph=True)
        (gg,) = torch.autograd.grad(g.sum(), lengths)
        assert torch.isfinite(g).all() and torch.isfinite(gg).all()
        if contact <= 0.5:
            assert torch.equal(w[:2], torch.zeros_like(w[:2]))
            assert torch.equal(g, torch.zeros_like(g))
            assert torch.equal(gg, torch.zeros_like(gg))


def test_envelope_must_end_before_the_neighbour_cutoff():
    with pytest.raises(ValueError, match="envelope.*r_max"):
        make_model(lr_arguments=lr(envelope=(0.5, 2.0)))


def test_envelope_is_identity_on_fitted_geometries_and_kills_contacts(device):
    model = make_model(lr_arguments=lr(), device=device)
    plain = make_model(lr_arguments=lr(envelope=None), device=device)
    plain.load_state_dict(
        {
            k: v
            for k, v in model.state_dict().items()
            if not k.startswith("lr_charge_envelope") and k != "lr_covalent_radii"
        }
    )
    atoms = water_box(4, 6.0, 0)
    data = to_batch([atoms], device=device)
    w = model.envelope_factors(*edges_of(data))
    assert torch.equal(w, torch.ones_like(w))
    out, ref = model(data, compute_force=True), plain(data, compute_force=True)
    # the same as the model without an envelope on a normal box (x * 1 is exact;
    # CUDA's scatter order is not deterministic, hence the tolerance)
    assert torch.allclose(out["charges"], ref["charges"], atol=1e-12, rtol=0)
    assert torch.allclose(out["energy"], ref["energy"], atol=1e-10, rtol=0)
    assert torch.allclose(out["forces"], ref["forces"], atol=1e-10, rtol=0)
    # a 0.4 A O-H contact (0.41 r_cov): both atoms' charges are switched off,
    # the others untouched, the total still exact
    squeezed, o, h = compress(atoms, 0.4)
    d2 = to_batch([squeezed], device=device)
    w2 = model.envelope_factors(*edges_of(d2))
    assert float(w2[[o, h]].max()) < 1e-200
    others = [i for i in range(len(squeezed)) if i not in (o, h)]
    assert torch.equal(
        w2[others], torch.ones(len(others), dtype=w2.dtype, device=device)
    )
    out2 = model(d2, compute_force=True)
    assert float(out2["charges_raw"][[o, h]].abs().max()) < 1e-100
    assert torch.allclose(
        out2["charges"].sum(),
        torch.zeros((), dtype=w2.dtype, device=device),
        atol=1e-12,
    )
    assert torch.isfinite(out2["forces"]).all()
    # the engine's path agrees
    graph = model.forward_graph(
        d2["node_attrs"],
        d2["edge_index"],
        d2["positions"][d2["edge_index"][1]]
        - d2["positions"][d2["edge_index"][0]]
        + d2["shifts"],
    )
    assert torch.allclose(graph["charges_raw"], out2["charges_raw"], atol=1e-12)


def test_forces_are_the_gradient_inside_the_switch(device):
    # a contact in the switching window, where the envelope's own gradient counts
    model = make_model(lr_arguments=lr(charge_scale=1.0), device=device)
    squeezed, o, h = compress(water_box(4, 6.0, 0), 0.97 * 0.65)
    data = to_batch([squeezed], device=device)
    w = model.envelope_factors(*edges_of(data))
    assert 0.01 < float(w[h]) < 0.99
    out = model(data, compute_force=True)
    fd = fd_forces(model, data)
    assert float((out["forces"] - fd).abs().max()) < 2e-6


def test_state_dict_and_config_round_trip(device, tmp_path):
    model = make_model(lr_arguments=lr(), device=device)
    sd = model.state_dict()
    assert "lr_charge_envelope" in sd and "lr_covalent_radii" in sd
    assert (
        "lr_charge_envelope"
        not in make_model(lr_arguments=lr(envelope=None), device=device).state_dict()
    )
    config = scripts_utils.extract_config_mace_model(model)
    assert config["lr_arguments"]["charge_net"]["envelope"] == [0.5, 0.8]
    twin = MACELR(**config).to(device)
    twin.load_state_dict(sd)
    data = to_batch([compress(water_box(4, 6.0, 0), 0.6)[0]], device=device)
    assert torch.allclose(twin(data)["charges"], model(data)["charges"], atol=1e-12)
    other = MACELR(
        **{
            **config,
            "lr_arguments": {
                **config["lr_arguments"],
                "charge_net": {
                    **config["lr_arguments"]["charge_net"],
                    "envelope": [0.4, 0.7],
                },
            },
        }
    ).to(device)
    with pytest.raises(ValueError, match="envelope"):
        other.load_state_dict(sd)
    with pytest.raises(
        RuntimeError
    ):  # an unexpected buffer for a model without an envelope
        make_model(lr_arguments=lr(envelope=None), device=device).load_state_dict(sd)
    assert "charge_envelope=[0.5, 0.8]" in model.extra_repr()
    path = tmp_path / "env.model"
    torch.save(model, path)
    loaded = load_model(str(path), device=device)
    assert torch.allclose(loaded(data)["charges"], model(data)["charges"], atol=1e-12)
    # a model pickled before the envelope existed behaves as if none is set
    old = make_model(lr_arguments=lr(envelope=None), device=device)
    del old.charge_envelope
    assert old.envelope_factors(*edges_of(data)) is None
    assert torch.isfinite(old(data)["energy"]).all()
    # and its settings keep saying so after a round trip through pickle
    import pickle

    settings = pickle.loads(pickle.dumps(old.lr_settings.charge_net))
    assert settings.envelope is None
    state = dict(settings.__dict__)
    del state["envelope"]
    older = ChargeNetSettings.__new__(ChargeNetSettings)
    older.__setstate__(state)
    assert older.envelope is None


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="the evaluator runs on the GPU"
)
def test_engine_matches_the_batched_model_with_an_envelope():
    from mace.tools import AtomicNumberTable

    from mace_lr.nvalchemi import DistributedEvaluator
    from tests.engine_fixture import DEVICE, LONG_RANGE, atoms_of, build, frame

    args = {
        **LONG_RANGE,
        "charge_net": {
            **LONG_RANGE["charge_net"],
            "envelope": [0.5, 0.8],
            "charge_scale": 1.0,
        },
    }
    model = build(lr_arguments=args)
    coord, atype, cell = frame()
    coord = coord.clone()
    # push one H onto its O: inside the switching window
    numbers = atype[0].cpu().numpy()
    o = int(np.argmax(numbers))  # the first O (type 1)
    hs = np.where(numbers == 0)[0]
    pos = coord[0].cpu().numpy()
    d = np.linalg.norm(pos[hs] - pos[o], axis=1)
    h = int(hs[np.argmin(d)])
    v = pos[h] - pos[o]
    pos[h] = pos[o] + v / np.linalg.norm(v) * 0.97 * 0.65
    coord[0] = torch.as_tensor(pos, dtype=coord.dtype, device=coord.device)
    data = to_batch(
        [atoms_of(coord, atype, cell)],
        r_max=6.0,
        device=DEVICE,
        z_table=AtomicNumberTable([1, 8]),
    )
    ref = model(data, compute_force=True)
    w = model.envelope_factors(*edges_of(data))
    assert 0.01 < float(w[h]) < 0.99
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

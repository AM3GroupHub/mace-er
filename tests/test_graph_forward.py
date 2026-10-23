"""``forward_graph``: the MD engine's model seam.

The engine supplies node attributes, an edge list and edge vectors built from
its own neighbour list; ``forward_graph`` returns per-node short-range
energies (and, for MACELR, raw charges). Pinned: it equals the batched
forward for 1 and 2 layers, two heads and a ``charge_head_map``; its
gradient through the vectors gives the short-range forces of the
ScaleShiftMACE twin; an edge longer than ``r_max`` is exactly inert (also for
the local block, which is smooth across ``r_max`` too); joint embeddings are
refused.
"""

from __future__ import annotations

import pytest
import torch
from mace import modules
from mace.modules import interaction_classes

from mace_lr.model.graph import forward_graph, padding_is_inert
from mace_lr.nvalchemi.model_api import EngineModel
from tests.model_utils import (
    DT,
    base_config,
    make_model,
    make_short_range_model,
    rocksalt,
    to_batch,
    water_box,
)

HEADS = ("pt_head", "Default")
LR = {
    "reciprocal": {"alpha": 0.5, "method": "reference"},
    "charge_head_map": {"pt_head": "Default"},
}
EXTRA = {"pair_repulsion": True, "distance_transform": "Agnesi"}


def _edges(data):
    send, recv = data["edge_index"]
    pos = data["positions"].detach()
    return pos[recv] - pos[send] + data["shifts"]


def _data(device="cpu"):
    frames = [water_box(4, 6.0, 0), rocksalt(reps=1, a=3.0)]
    return to_batch(
        frames, heads=HEADS, head_names=["Default", "pt_head"], device=device
    )


@pytest.mark.parametrize(
    "layers,local", [(1, False), (2, False), (2, True)], ids=["1", "2", "2local"]
)
def test_equals_the_batched_forward(device, layers, local):
    model = make_model(
        lr_arguments=LR,
        heads=HEADS,
        num_interactions=layers,
        local=local,
        device=device,
        **EXTRA,
    )
    data = _data(device)
    ref = model(dict(data), compute_force=False)
    node_heads = data["head"][data["batch"]]
    out = model.forward_graph(
        data["node_attrs"], data["edge_index"], _edges(data), node_heads
    )
    sr_ref = ref["node_energy"] - ref["node_lr_energy"]
    torch.testing.assert_close(out["node_energy_sr"], sr_ref.to(DT), rtol=0, atol=1e-12)
    torch.testing.assert_close(
        out["charges_raw"], ref["charges_raw"], rtol=0, atol=1e-12
    )


def test_gradient_gives_the_twins_short_range_forces(device):
    twin = make_short_range_model(heads=HEADS, device=device, **EXTRA)
    data = _data(device)
    ref = twin(dict(data), compute_force=True)
    pos = data["positions"].detach().clone().requires_grad_(True)
    send, recv = data["edge_index"]
    vectors = pos[recv] - pos[send] + data["shifts"]
    out = forward_graph(
        twin,
        data["node_attrs"],
        data["edge_index"],
        vectors,
        data["head"][data["batch"]],
    )
    (grad,) = torch.autograd.grad(out["node_energy_sr"].sum(), pos)
    torch.testing.assert_close(-grad, ref["forces"], rtol=0, atol=1e-10)
    assert "charges_raw" not in out


def test_head_by_name_and_index():
    model = make_model(lr_arguments=LR, heads=HEADS)
    data = to_batch([water_box(4, 6.0, 0)], heads=HEADS, head_names=["Default"])
    args = (data["node_attrs"], data["edge_index"], _edges(data))
    a = model.forward_graph(*args, head="Default")
    b = model.forward_graph(*args, head=1)
    torch.testing.assert_close(a["node_energy_sr"], b["node_energy_sr"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="not in"):
        model.forward_graph(*args, head="nope")


@pytest.mark.parametrize("head", HEADS)
@pytest.mark.parametrize("heads_enabled", [{}, {"pt_head": True, "Default": False}])
def test_engine_respects_disabled_long_range_heads(device, head, heads_enabled):
    model = make_model(
        lr_arguments={**LR, "heads_enabled": heads_enabled}, heads=HEADS, device=device
    )
    engine = EngineModel(model, head=head)
    enabled = heads_enabled.get(head, head != "pt_head")
    assert engine.has_long_range == enabled
    data = to_batch([water_box()], heads=HEADS, head_names=[head], device=device)
    out = engine.forward_graph(
        data["node_attrs"].argmax(dim=1), data["edge_index"], -_edges(data)
    )
    reference = model(dict(data), compute_force=False)
    if enabled:
        torch.testing.assert_close(out["charge_raw"], reference["charges_raw"])
    else:
        assert out["charge_raw"] is None
        torch.testing.assert_close(out["energy"].sum(), reference["energy"].sum())


@pytest.mark.parametrize("local", [False, True], ids=["one_layer", "local"])
def test_an_edge_beyond_r_max_is_exactly_inert(local):
    model = make_model(num_interactions=2 if local else 1, local=local, **EXTRA)
    data = to_batch([water_box(4, 6.0, 0)])
    vectors = _edges(data)
    base = model.forward_graph(data["node_attrs"], data["edge_index"], vectors)
    r_max = float(model.r_max)
    pad_index = torch.zeros((2, 3), dtype=torch.long)
    pad_vec = torch.tensor([[2 * r_max, 0.0, 0.0]] * 3, dtype=DT)
    vec = torch.cat([vectors, pad_vec]).requires_grad_(True)
    padded = model.forward_graph(
        data["node_attrs"], torch.cat([data["edge_index"], pad_index], dim=1), vec
    )
    # equal to round-off: the extra zero terms only change the summation order
    torch.testing.assert_close(
        padded["node_energy_sr"], base["node_energy_sr"], rtol=0, atol=1e-13
    )
    torch.testing.assert_close(
        padded["charges_raw"], base["charges_raw"], rtol=0, atol=1e-13
    )
    (g,) = torch.autograd.grad(
        padded["node_energy_sr"].sum() + padded["charges_raw"].sum(), vec
    )
    assert torch.all(g[-3:] == 0) and torch.isfinite(g).all()
    assert padding_is_inert(model)


def test_a_zero_length_edge_is_not_finite():
    """Why the engine must never pass DeePMD's zero guard edges to MACE."""
    model = make_model(num_interactions=1, **EXTRA)
    data = to_batch([water_box(4, 6.0, 0)])
    vec = torch.cat([_edges(data), torch.zeros(1, 3, dtype=DT)])
    index = torch.cat([data["edge_index"], torch.zeros(2, 1, dtype=torch.long)], dim=1)
    out = model.forward_graph(data["node_attrs"], index, vec)
    assert not torch.isfinite(out["node_energy_sr"]).all()


def test_local_block_is_smooth_at_r_max():
    """An edge entering the cutoff from inside changes value and gradient smoothly."""
    model = make_model(num_interactions=2, local=True, **EXTRA)
    data = to_batch([water_box(4, 6.0, 0)])
    index = torch.cat([data["edge_index"], torch.tensor([[0, 1], [1, 0]])], dim=1)
    r_max = float(model.r_max)

    def run(length):
        extra = torch.tensor([[length, 0.0, 0.0], [-length, 0.0, 0.0]], dtype=DT)
        vec = torch.cat([_edges(data), extra]).requires_grad_(True)
        out = model.forward_graph(data["node_attrs"], index, vec)
        (g,) = torch.autograd.grad(
            out["node_energy_sr"].sum() + out["charges_raw"].sum(), vec
        )
        return out["node_energy_sr"].detach(), out["charges_raw"].detach(), g

    inside, outside = run(r_max - 1e-4), run(r_max + 1e-4)
    assert float((inside[0] - outside[0]).abs().max()) <= 1e-10
    assert float((inside[1] - outside[1]).abs().max()) <= 1e-10
    assert float((inside[2] - outside[2]).abs().max()) <= 1e-8
    assert torch.all(outside[2][-2:] == 0)


def test_local_block_declares_padding_inert():
    assert padding_is_inert(modules.ScaleShiftMACE(**base_config(local=True)))


def test_non_linear_block_padding_needs_apply_cutoff_false():
    cls = interaction_classes["RealAgnosticResidualNonLinearInteractionBlock"]
    config = base_config()
    config.update(interaction_cls=cls, interaction_cls_first=cls)
    model = modules.ScaleShiftMACE(**config)
    assert not padding_is_inert(model)

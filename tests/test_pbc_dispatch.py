"""One MACE batch mixing a molecule (FFF), a bulk cell (TTT), a slab (TTF)
and a graph whose head has the long-range term disabled."""

from __future__ import annotations

import pytest
import torch
from mace.tools.scatter import scatter_sum

from tests.model_utils import (
    make_model,
    rocksalt,
    rocksalt_slab,
    to_batch,
    water_box,
    water_cluster,
)

SLAB_LR = {
    # charge_scale 1: charges large enough that the slab correction (quadratic
    # in them) is far above round-off whatever the random draw. No envelope:
    # the synthetic a = 2.8 A rocksalt has Na-Cl contacts at 0.52 covalent-radius
    # sums, inside the default window, which would switch every charge off.
    "charge_net": {"charge_scale": 1.0, "envelope": None},
    "reciprocal": {
        "alpha": 0.5,
        "method": "reference",
        "slab_correction": True,
        "slab_open_axis_length": 30.0,
    },
    "heads_enabled": {"other": False},
}
HEADS = ("Default", "other")


def _per_graph(out, data, num_graphs):
    return scatter_sum(out["node_lr_energy"], data["batch"], dim=0, dim_size=num_graphs)


def test_mixed_batch_matches_standalone_evaluation(device):
    model = make_model(lr_arguments=SLAB_LR, heads=HEADS, device=device)
    frames = [
        water_cluster(3, seed=0),
        rocksalt(reps=1, a=3.0),
        rocksalt_slab(),
        water_box(3, 6.5, 1),
    ]
    head_names = ["Default", "Default", "Default", "other"]
    data = to_batch(frames, heads=HEADS, head_names=head_names, device=device)
    assert data["pbc"].tolist() == [
        [False] * 3,
        [True] * 3,
        [True, True, False],
        [True] * 3,
    ]
    out = model(data, compute_force=True)
    assert torch.isfinite(out["energy"]).all() and torch.isfinite(out["forces"]).all()
    assert float(out["lr_energy"][3]) == 0.0  # disabled head
    assert (
        float(out["lr_energy"][0].abs()) > 1e-8
        and float(out["lr_energy"][2].abs()) > 1e-8
    )
    start = 0
    for g, (atoms, head) in enumerate(zip(frames, head_names, strict=True)):
        single = model(
            to_batch([atoms], heads=HEADS, head_names=[head], device=device),
            compute_force=True,
        )
        n = len(atoms)
        assert abs(float(out["energy"][g] - single["energy"][0])) <= 1e-10, g
        assert abs(float(out["lr_energy"][g] - single["lr_energy"][0])) <= 1e-10, g
        assert (
            float((out["forces"][start : start + n] - single["forces"]).abs().max())
            <= 1e-10
        ), g
        assert (
            float((out["charges"][start : start + n] - single["charges"]).abs().max())
            <= 1e-10
        ), g
        start += n


def test_isolated_graph_uses_the_erf_kernel_not_the_dummy_cell(device):
    """MACE gives a molecule an inflated dummy cell; it must never reach the Ewald sum."""
    model = make_model(device=device)
    data = to_batch([water_cluster(3, seed=0)], device=device)
    assert data["pbc"].tolist() == [[False, False, False]]
    assert (
        float(torch.linalg.det(data["cell"].view(3, 3)).abs()) > 1e3
    )  # the dummy cell is huge
    out = model(data, compute_force=True)
    # scaling the dummy cell must not change anything for an isolated graph
    data2 = dict(data)
    data2["cell"] = data["cell"] * 3.0
    out2 = model(data2, compute_force=True)
    assert abs(float(out["energy"] - out2["energy"])) <= 1e-12
    assert float((out["forces"] - out2["forces"]).abs().max()) <= 1e-12
    assert float(out["lr_energy"].abs()) > 1e-8


def test_slab_without_the_correction_is_refused(device):
    model = make_model(device=device)  # slab_correction off
    data = to_batch([rocksalt_slab()], device=device)
    with pytest.raises(ValueError, match="slab_correction: true"):
        model(data, compute_force=False)


def test_wire_is_refused(device):
    model = make_model(lr_arguments=SLAB_LR, heads=HEADS, device=device)
    atoms = rocksalt_slab()
    atoms.set_pbc([True, False, False])
    data = to_batch([atoms], heads=HEADS, device=device)
    with pytest.raises(NotImplementedError):
        model(data, compute_force=False)


def test_slab_forces_and_charges_are_finite_and_slab_energy_depends_on_correction(
    device,
):
    with_yb = make_model(lr_arguments=SLAB_LR, heads=HEADS, device=device)
    plain_lr = {
        "charge_net": {"charge_scale": 1.0, "envelope": None},
        "reciprocal": {"alpha": 0.5, "method": "reference"},
        "heads_enabled": {"other": False},
    }
    without = make_model(lr_arguments=plain_lr, heads=HEADS, device=device)
    atoms = rocksalt_slab()
    data = to_batch([atoms], heads=HEADS, device=device)
    out = with_yb(data, compute_force=True)
    assert torch.isfinite(out["forces"]).all()
    atoms3d = atoms.copy()
    atoms3d.set_pbc(True)
    e3d = without(to_batch([atoms3d], heads=HEADS, device=device), compute_force=False)[
        "lr_energy"
    ]
    assert abs(float(out["lr_energy"] - e3d)) > 1e-6  # the correction did something

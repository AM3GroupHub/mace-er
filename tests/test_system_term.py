"""The MD engine's long-range term (``mace_er.lr.system``).

Pinned: it equals the training term on the same system (3D PME and Ewald, a
slab with the open axis padded to the length the training term substitutes);
cached k-vectors change nothing; with the cell check off a forward and a
backward read nothing back from the device; ``system_mesh`` never meshes
coarser than ``1/(2 alpha)``; ``system_reciprocal`` maps a MACEER model's
settings (``reference`` -> ``ewald``, training-only keys dropped).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mace_er.lr.system import (
    SystemLongRangeEnergy,
    normalise_settings,
    system_mesh,
    system_reciprocal,
)
from mace_er.lr.term import LongRangeEnergy
from tests.model_utils import make_model

DT = torch.float64


def _system(n=24, box=9.0, seed=0, device="cpu", slab=False):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g, dtype=DT) * box
    if slab:
        pos[:, 2] = pos[:, 2] * 0.4 + 2.0
    q = torch.randn(n, generator=g, dtype=DT)
    q = q - q.mean()
    cell = torch.eye(3, dtype=DT) * box
    return pos.to(device), q.to(device), cell.to(device)


def _training(term, pos, q, cell, pbc):
    n = pos.shape[0]
    return term(
        pos, q, cell.reshape(1, 3, 3), torch.zeros(n, dtype=torch.long, device=pos.device),
        torch.tensor([pbc], device=pos.device), num_graphs=1,
    )  # fmt: skip


@pytest.mark.parametrize("method", ["pme", "ewald"])
def test_equals_the_training_term_in_3d(device, method):
    pos, q, cell = _system(device=device)
    knobs = (
        {"mesh_dimensions": [16, 16, 16]} if method == "pme" else {"accuracy": 1e-10}
    )
    train = LongRangeEnergy(alpha=0.5, method=method, **knobs)
    settings = system_reciprocal(train.serialize(), cell, [True] * 3)
    if method == "pme":
        settings["mesh_dimensions"] = [16, 16, 16]
    ours = SystemLongRangeEnergy(**settings)
    e_train = _training(train, pos, q, cell, [True] * 3)
    e_ours = ours(pos[None], q[None], cell[None])[0, :, 0]
    torch.testing.assert_close(e_ours, e_train, rtol=0, atol=1e-10)


def test_equals_the_training_term_on_a_slab(device):
    pos, q, cell = _system(device=device, slab=True)
    train = LongRangeEnergy(
        alpha=0.5, method="ewald", accuracy=1e-10, slab_correction=True,
        slab_open_axis_length=27.0,
    )  # fmt: skip
    padded = cell.clone()
    padded[2, 2] = 27.0
    ours = SystemLongRangeEnergy(
        **system_reciprocal(train.serialize(), padded, [True, True, False])
    )
    assert ours.slab_correction
    e_train = _training(train, pos, q, cell, [True, True, False])
    e_ours = ours(pos[None], q[None], padded[None])[0, :, 0]
    torch.testing.assert_close(e_ours, e_train, rtol=0, atol=1e-10)


def test_cached_k_vectors_change_nothing(device):
    pos, q, cell = _system(device=device)
    term = SystemLongRangeEnergy(alpha=0.5, mesh_dimensions=[16, 16, 16])
    p = pos.clone().requires_grad_(True)
    e0 = term(p[None], q[None], cell[None]).sum()
    (g0,) = torch.autograd.grad(e0, p)
    term.set_k_vectors(cell)
    p = pos.clone().requires_grad_(True)
    e1 = term(p[None], q[None], cell[None]).sum()
    (g1,) = torch.autograd.grad(e1, p)
    torch.testing.assert_close(e1, e0, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g1, g0, rtol=1e-10, atol=1e-12)


@pytest.mark.gpu
def test_no_host_reads_with_cached_k_vectors():
    pos, q, cell = _system(device="cuda")
    term = SystemLongRangeEnergy(alpha=0.5, mesh_dimensions=[16, 16, 16])
    term.check_cell = False
    term.set_k_vectors(cell)
    p = pos.clone().requires_grad_(True)
    term(p[None], q[None], cell[None]).sum().backward()  # warm-up (kernel compile)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        p = pos.clone().requires_grad_(True)
        term(p[None], q[None], cell[None]).sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert torch.isfinite(p.grad).all()


def test_system_mesh():
    s = {"alpha": 0.4, "mesh_dimensions": [10, 10, 10]}
    assert system_mesh(s, np.eye(3) * 12.429) == (10, 10, 10)
    assert system_mesh(s, np.eye(3) * 49.716) == (40, 40, 40)
    assert system_mesh(s, np.eye(3) * 5.0) == (10, 10, 10)
    assert system_mesh(
        {"alpha": 0.4, "mesh_spacing": 1.1}, np.diag([30.0, 30.0, 480.0])
    ) == (28, 28, 437)
    assert system_mesh({"alpha": 0.4, "mesh_dimensions": [12, 12, None], "mesh_spacing": 1.0},
                       np.diag([12.0, 12.0, 52.0])) == (12, 12, 52)  # fmt: skip


def test_system_reciprocal_from_a_model():
    model = make_model(
        lr_arguments={"reciprocal": {"alpha": 0.6, "method": "reference"}}
    )
    settings = system_reciprocal(
        model.lr_settings.reciprocal, np.eye(3) * 10.0, [True] * 3
    )
    assert settings["method"] == "ewald" and "isolated" not in settings
    SystemLongRangeEnergy(**settings)
    assert "slab_open_axis_length" not in normalise_settings(
        {
            "alpha": 0.4,
            "method": "pme",
            "slab_open_axis_length": 40.0,
            "mesh_spacing": 1.0,
        }
    )
    with pytest.raises(ValueError, match="open"):
        system_reciprocal({"alpha": 0.4}, np.eye(3), [True, False, False])


def test_long_range_energy_for():
    model = make_model(
        lr_arguments={
            "reciprocal": {"alpha": 0.6, "method": "pme", "mesh_dimensions": [8, 8, 8]}
        }
    )
    term = model.long_range_energy_for(np.eye(3) * 12.0, [True] * 3)
    assert term.mesh_dimensions == (15, 15, 15)  # ceil(2 * 0.6 * 12)
    slab = model.long_range_energy_for(np.diag([12.0, 12.0, 40.0]), [True, True, False])
    assert slab.slab_correction and slab.pbc == (True, True, False)
    ewald = model.long_range_energy_for(
        np.eye(3) * 12.0, [True] * 3, {"method": "ewald"}
    )
    assert ewald.method == "ewald"
    with pytest.raises(ValueError, match="alpha"):
        model.long_range_energy_for(np.eye(3) * 12.0, [True] * 3, {"alpha": 0.5})


@pytest.mark.parametrize("method", ["pme", "ewald", "reference"])
def test_accuracy_override_replaces_the_resolved_cutoff(method):
    model = make_model(lr_arguments={"reciprocal": {"alpha": 0.6, "method": method}})
    original = model.lr_arguments
    runtime = {"method": "ewald", "accuracy": 1e-12}
    expected = LongRangeEnergy(alpha=0.6, **runtime).k_cutoff
    term = model.long_range_energy_for(np.eye(3) * 12.0, [True] * 3, runtime)
    assert term.k_cutoff == pytest.approx(expected)
    assert model.lr_arguments == original
    model.set_long_range(**runtime)
    assert model.long_range_energy.k_cutoff == pytest.approx(expected)


def test_system_reciprocal_preserves_accuracy():
    settings = system_reciprocal(
        {"alpha": 0.6, "method": "ewald", "accuracy": 1e-12},
        np.eye(3) * 12.0,
        [True] * 3,
    )
    term = SystemLongRangeEnergy(**settings)
    expected = LongRangeEnergy(alpha=0.6, method="ewald", accuracy=1e-12)
    assert term.k_cutoff == pytest.approx(expected.k_cutoff)


def test_system_reciprocal_for_a_cluster():
    from mace_er.lr.system import SystemIsolatedEnergy, system_long_range_energy

    settings = {
        "alpha": 0.6,
        "method": "pme",
        "mesh_dimensions": [16, 16, 16],
        "spline_order": 6,
        "isolated": "erf",
        "max_isolated_atoms": 10,
    }
    cell = np.eye(3) * 60.0
    out = system_reciprocal(settings, cell, [False] * 3)
    assert out == {"method": "isolated", "alpha": 0.6, "pbc": [False, False, False]}
    term = system_long_range_energy(
        settings, cell, [False] * 3, default_kernel_dtype=torch.float32
    )
    assert isinstance(term, SystemIsolatedEnergy)
    assert term.kernel_dtype is torch.float32 and term.mesh_dimensions is None
    assert term.pbc == (False, False, False) and term.needs_cell is False
    explicit = system_long_range_energy(
        {**settings, "isolated_dtype": "float64"},
        cell,
        [False] * 3,
        default_kernel_dtype=torch.float32,
    )
    assert explicit.kernel_dtype is torch.float64
    assert (
        SystemIsolatedEnergy.deserialize(explicit.serialize()).kernel_dtype
        is torch.float64
    )
    with pytest.raises(ValueError, match="isolated_dtype"):
        system_reciprocal({**settings, "isolated_dtype": "float64"}, cell, [True] * 3)
    with pytest.raises(ValueError, match="wire"):
        system_reciprocal(settings, cell, [True, False, False])
    with pytest.raises(ValueError, match="clusters"):
        system_reciprocal({"alpha": 0.4, "method": "isolated"}, cell, [True] * 3)
    with pytest.raises(TypeError, match="unexpected"):
        SystemIsolatedEnergy(alpha=0.4, mesh_dimensions=[8, 8, 8])


def test_the_isolated_system_term_matches_the_training_term(device):
    from mace_er.lr import IsolatedLongRangeEnergy
    from mace_er.lr.system import SystemIsolatedEnergy

    rng = np.random.default_rng(3)
    pos = torch.tensor(
        rng.uniform(0.0, 8.0, size=(2, 9, 3)), dtype=torch.float64, device=device
    )
    q = rng.normal(size=(2, 9))
    q = torch.tensor(
        q - q.mean(axis=1, keepdims=True), dtype=torch.float64, device=device
    )
    system = SystemIsolatedEnergy(alpha=0.5)(pos, q, None)
    assert system.shape == (2, 9, 1)
    train = IsolatedLongRangeEnergy(alpha=0.5)
    for f in range(2):
        assert torch.allclose(system[f, :, 0], train(pos[f], q[f]), atol=1e-12)
    mask = torch.ones((2, 9), dtype=torch.bool, device=device)
    mask[1, 7:] = False
    masked = SystemIsolatedEnergy(alpha=0.5)(pos, q, None, mask=mask)
    assert float(masked[1, 7:].abs().max()) == 0.0
    assert torch.allclose(masked[1, :7, 0], train(pos[1, :7], q[1, :7]), atol=1e-12)
    single = SystemIsolatedEnergy(alpha=0.5, kernel_dtype="float32")(pos, q, None)
    assert single.dtype == torch.float64
    assert float((single - system).abs().max()) < 1e-5


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.float16, torch.bfloat16, "float16"]
)
def test_isolated_kernel_rejects_unsupported_dtypes(dtype):
    from mace_er.lr.system import SystemIsolatedEnergy

    with pytest.raises(ValueError, match="kernel_dtype"):
        SystemIsolatedEnergy(kernel_dtype=dtype)


def test_long_range_energy_for_a_cluster():
    from mace_er.lr.system import SystemIsolatedEnergy

    model = make_model(
        lr_arguments={
            "reciprocal": {"alpha": 0.6, "method": "pme", "mesh_dimensions": [8, 8, 8]}
        }
    )
    cell = np.eye(3) * 50.0
    term = model.long_range_energy_for(cell, [False] * 3)
    assert isinstance(term, SystemIsolatedEnergy)
    assert term.alpha == 0.6 and term.kernel_dtype is next(model.parameters()).dtype
    single = model.long_range_energy_for(
        cell, [False] * 3, {"isolated_dtype": "float32"}
    )
    assert single.kernel_dtype is torch.float32
    with pytest.raises(ValueError, match="isolated_dtype"):
        model.long_range_energy_for(
            np.eye(3) * 12.0, [True] * 3, {"isolated_dtype": "float32"}
        )
    # an unknown method is refused here too, where the cluster term would
    # otherwise drop it without a word
    with pytest.raises(ValueError, match="method must be one of"):
        model.long_range_energy_for(cell, [False] * 3, {"method": "bogus"})


def test_slab_correction_is_stored_as_a_bool():
    """An integer flag from a settings file serialises back as a bool."""
    term = SystemLongRangeEnergy(
        alpha=0.5, method="ewald", accuracy=1e-10, slab_correction=1,
        pbc=[True, True, False],
    )  # fmt: skip
    assert term.slab_correction is True
    assert term.serialize()["slab_correction"] is True


def test_a_missing_box_points_at_the_isolated_sum():
    """The periodic engine term needs a cell; for a system without one the
    message names the isolated sum the engine now has, not a term it lacks."""
    term = SystemLongRangeEnergy(alpha=0.5, mesh_dimensions=[8, 8, 8])
    pos = torch.zeros((1, 2, 3), dtype=torch.float64)
    q = torch.zeros((1, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="pbc all False"):
        term(pos, q, None)

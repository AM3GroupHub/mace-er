"""Hessians of MACELR: short-range (MACE's vmap) + long-range (one backward per row)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mace_lr.ase import LongRangeCalculator
from mace_lr.model.hessian import hessian_matrix, hessian_rows, lr_hessians
from tests.model_utils import (
    REFERENCE_LR,
    make_model,
    make_short_range_model,
    rocksalt,
    rocksalt_slab,
    to_batch,
    water_box,
    water_cluster,
)

CHARGE_NET = {"type": "mlp", "neuron": [16], "charge_scale": 0.5}


def lr(method="reference", **extra):
    rec = {"alpha": 0.5, "method": method}
    if method == "pme":
        rec.update(mesh_dimensions=[10, 10, 10], spline_order=4)
    else:
        rec.update(dict(REFERENCE_LR["reciprocal"]))
        rec["method"] = method
    return {"charge_net": dict(CHARGE_NET), "reciprocal": rec, **extra}


def fd_hessian(model, data, h=1e-4):
    """(3N, 3N) central differences of the analytic forces: H[k] = -dF/dx_k."""
    pos0 = data["positions"].detach().clone()
    n3 = pos0.numel()
    out = torch.zeros(n3, n3, dtype=pos0.dtype, device=pos0.device)
    for k in range(n3):
        cols = []
        for sgn in (1.0, -1.0):
            p = pos0.clone()
            p.view(-1)[k] += sgn * h
            cols.append(
                model({**data, "positions": p}, compute_force=True)["forces"]
                .detach()
                .reshape(-1)
            )
        out[k] = -(cols[0] - cols[1]) / (2 * h)
    return out


def check(model, data, tol, device):
    out = model(data, compute_hessian=True)
    n = data["positions"].shape[0]
    assert out["hessian"].shape == (3 * n, n, 3)
    H = hessian_matrix(out["hessian"])
    assert torch.isfinite(H).all()
    fd = fd_hessian(model, data)
    scale = max(1.0, float(fd.abs().max()))  # FD truncation grows with the curvature
    assert float((H - fd).abs().max()) < tol * scale, float((H - fd).abs().max())
    # the parts add up; each part is symmetric and translation invariant
    assert torch.allclose(
        out["hessian"],
        out["hessian_short_range"] + out["hessian_long_range"],
        atol=1e-14,
    )
    for key in ("hessian", "hessian_long_range"):
        part = hessian_matrix(out[key])
        assert float((part - part.T).abs().max()) < tol
        assert float(out[key].sum(dim=1).abs().max()) < tol  # sum over atoms j
    return out


@pytest.mark.parametrize("method", ["reference", "ewald", "pme"])
def test_hessian_matches_finite_differences(method, device):
    model = make_model(lr_arguments=lr(method), device=device)
    data = to_batch([water_box(4, 6.0, 0)], device=device)
    out = check(model, data, 1e-4 if method == "pme" else 1e-6, device)
    assert float(out["hessian_long_range"].abs().max()) > 1e-3  # the term matters


def test_local_model_hessian_matches_finite_differences(device):
    """Two local layers: FD agreement, and MACE's vmap path (not the loop fallback)."""
    from mace.modules.utils import compute_hessians_loop

    model = make_model(lr_arguments=lr("reference"), device=device, local=True)
    data = to_batch([water_box(4, 6.0, 0)], device=device)
    check(model, data, 1e-6, device)
    pos = data["positions"].detach().clone().requires_grad_(True)
    forces = model({**data, "positions": pos}, training=True, compute_force=True)[
        "forces"
    ]
    rows = torch.eye(forces.numel(), dtype=forces.dtype, device=device)
    vmapped = torch.vmap(
        lambda v: torch.autograd.grad(-forces.reshape(-1), pos, v, retain_graph=True)[
            0
        ],
        chunk_size=16,
    )(rows)  # raises instead of falling back if an op has no batching rule
    assert torch.allclose(vmapped, compute_hessians_loop(forces, pos), atol=1e-12)


def test_short_range_part_is_the_plain_mace_hessian(device):
    # same weights, long-range term off: hessian_short_range equals ScaleShiftMACE's
    model = make_model(
        lr_arguments={**lr(), "heads_enabled": {"Default": False}}, device=device
    )
    plain = make_short_range_model(seed=1, device=device)
    plain.load_state_dict(model.state_dict(), strict=False)
    data = to_batch([water_box(4, 6.0, 0)], device=device)
    ours = model(data, compute_hessian=True)
    theirs = plain(data, compute_hessian=True)
    assert torch.allclose(ours["hessian_short_range"], theirs["hessian"], atol=1e-10)
    assert float(ours["hessian_long_range"].abs().max()) == 0.0
    assert torch.allclose(ours["hessian"], theirs["hessian"], atol=1e-10)


def test_isolated_and_slab(device):
    molecule = make_model(lr_arguments=lr(), device=device)
    check(molecule, to_batch([water_cluster(3, seed=0)], device=device), 1e-6, device)
    slab_lr = lr(method="reference")
    slab_lr["reciprocal"].update(slab_correction=True, slab_open_axis_length=30.0)
    slab_lr["charge_net"]["envelope"] = None  # a = 2.8 A rocksalt sits in the window
    slab = make_model(lr_arguments=slab_lr, device=device)
    check(slab, to_batch([rocksalt_slab()], device=device), 1e-6, device)


@pytest.mark.parametrize("kernel", ["auto", "chunked"])
@pytest.mark.parametrize("outputs", [{"training": True}, {"compute_hessian": True}])
def test_chunked_isolated_refuses_force_training_and_hessians(kernel, outputs, device):
    settings = lr()
    settings["reciprocal"].update(isolated_kernel=kernel, max_isolated_atoms=2)
    model = make_model(lr_arguments=settings, device=device)
    atoms = water_cluster(1, seed=0)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        model(to_batch([atoms], device=device), **outputs)


def test_charge_filter_envelope_and_charged_system(device):
    filt = make_model(
        lr_arguments={**lr(), "charge_filter": [0.05, 0.02]}, device=device
    )
    check(filt, to_batch([water_box(4, 6.0, 0)], device=device), 1e-6, device)
    # an O-H contact inside the envelope window (its factor between 0 and 1)
    atoms = water_box(4, 6.0, 0)
    v = atoms.get_distance(0, 1, mic=True, vector=True)
    atoms.positions[1] = atoms.positions[0] + v / np.linalg.norm(v) * 0.97 * 0.65
    model = make_model(lr_arguments=lr(), device=device)
    check(model, to_batch([atoms], device=device), 1e-6, device)
    charged = to_batch([water_box(4, 6.0, 0, total_charge=1.0)], device=device)
    check(model, charged, 1e-6, device)
    # a bulk ionic cell, envelope off (contacts at 0.52 sums)
    ionic = make_model(
        lr_arguments={**lr(), "charge_net": {**CHARGE_NET, "envelope": None}},
        device=device,
    )
    check(ionic, to_batch([rocksalt(reps=1, a=3.0)], device=device), 1e-6, device)


def test_batch_is_block_diagonal(device):
    model = make_model(lr_arguments=lr(), device=device)
    a, b = water_box(3, 6.0, 0), water_box(4, 6.5, 1)
    both = model(to_batch([a, b], device=device), compute_hessian=True)["hessian"]
    ha = model(to_batch([a], device=device), compute_hessian=True)["hessian"]
    hb = model(to_batch([b], device=device), compute_hessian=True)["hessian"]
    na = len(a)
    assert torch.allclose(both[: 3 * na, :na], ha, atol=1e-10)
    assert torch.allclose(both[3 * na :, na:], hb, atol=1e-10)
    assert float(both[: 3 * na, na:].abs().max()) == 0.0
    assert float(both[3 * na :, :na].abs().max()) == 0.0


def test_refusals_and_rows_helper(device):
    model = make_model(lr_arguments=lr(), device=device)
    data = to_batch([water_box(3, 6.0, 0)], device=device)
    with pytest.raises(NotImplementedError, match="compute_hessian"):
        model(data, compute_hessian=True, compute_stress=True)
    with pytest.raises(NotImplementedError, match="compute_hessian"):
        model(data, compute_hessian=True, compute_virials=True)
    data["cell"].requires_grad_(True)
    with pytest.raises(NotImplementedError, match="fixed cell"):
        model(data, compute_hessian=True)
    # an unused row is zero, not an error
    x = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
    f = torch.stack([x[0] ** 2, torch.zeros(3, dtype=torch.float64)])
    rows = hessian_rows(f, x)
    assert rows.shape == (6, 2, 3) and float(rows[3:].abs().max()) == 0.0
    assert torch.allclose(rows[:3, 0], -2.0 * torch.eye(3, dtype=torch.float64))


def test_constant_and_position_independent_hessians(device, dtype):
    x = torch.ones(2, 3, dtype=dtype, device=device, requires_grad=True)
    constant = torch.tensor(2.0, dtype=dtype, device=device, requires_grad=True)
    zero = x.new_zeros((6, 2, 3))
    assert torch.equal(hessian_rows(torch.ones_like(x), x), zero)
    assert torch.equal(hessian_rows(constant.expand_as(x), x), zero)
    for sr, lr_energy in ((constant * x.sum(), constant), (x.new_tensor(1.0), x.sum())):
        h_sr, h_lr = lr_hessians(sr, lr_energy, x)
        assert h_sr.dtype == dtype and h_lr.dtype == dtype
        assert torch.equal(h_sr, zero) and torch.equal(h_lr, zero)


@pytest.mark.parametrize("count", [1, 2])
def test_hessian_calculator_cache_and_committee_units(device, count):
    models = [make_model(seed=i, device=device) for i in range(count)]
    calc = LongRangeCalculator(
        models=models,
        device=device,
        default_dtype="float64",
        energy_units_to_eV=2.0,
        length_units_to_A=3.0,
    )
    atoms = water_cluster(1)
    calc.get_potential_energy(atoms)
    shifted = atoms.copy()
    shifted.positions[1, 0] += 0.1
    h = calc.get_hessian(shifted)
    assert not calc.check_state(shifted)
    assert "energy" not in calc.results
    values = [h] if count == 1 else h
    for model, value in zip(models, values, strict=True):
        ref = model(to_batch([shifted], device=device), compute_hessian=True)["hessian"]
        np.testing.assert_allclose(value, ref.cpu().numpy() * (2.0 / 9.0), atol=1e-10)
    again = calc.get_hessian()
    for actual, expected in zip([again] if count == 1 else again, values, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_vmap_over_the_long_range_rows_is_not_relied_on(device):
    """Why the long-range part loops: torch.vmap over its rows is unreliable on
    this stack. It raises "Cannot access data pointer of Tensor that doesn't
    have storage" inside TorchScript on CUDA once the scripted e3nn blocks have
    been profiled (a few calls in), and nvalchemiops registers no batching
    rules. Where it does run it must agree with the loop; where it raises the
    loop is the only option. Both outcomes are accepted here."""
    model = make_model(lr_arguments=lr("ewald"), device=device)
    data = to_batch([water_box(16, 9.0, 0)], device=device)
    out = model(data, training=True, compute_force=True)
    pos = data["positions"]
    f_lr = -torch.autograd.grad(
        out["lr_energy"].sum(), pos, create_graph=True, retain_graph=True
    )[0]
    flat = f_lr.reshape(-1)

    def vjp(v):
        return torch.autograd.grad(-flat, pos, v, retain_graph=True)[0]

    eye = torch.eye(flat.shape[0], dtype=pos.dtype, device=pos.device)
    try:
        vmapped = torch.vmap(vjp, chunk_size=16)(eye)
    except RuntimeError:
        return
    assert torch.allclose(vmapped, hessian_rows(f_lr, pos), atol=1e-12)


def test_calculator(device, tmp_path):
    model = make_model(lr_arguments=lr("pme"), device=device)
    path = tmp_path / "m.model"
    torch.save(model, path)
    calc = LongRangeCalculator(
        model_paths=str(path), device=device, default_dtype="float64"
    )
    atoms = water_box(4, 6.0, 0)
    atoms.info["total_charge"] = 1.0
    h = calc.get_hessian(atoms)
    n = len(atoms)
    assert h.shape == (3 * n, n, 3)
    for key in ("hessian", "hessian_short_range", "hessian_long_range"):
        assert calc.results[key].shape == (3 * n, n, 3)
    np.testing.assert_allclose(
        calc.results["hessian"],
        calc.results["hessian_short_range"] + calc.results["hessian_long_range"],
        atol=1e-12,
    )
    data = to_batch([water_box(4, 6.0, 0, total_charge=1.0)], device=device)
    ref = model(data, compute_hessian=True)["hessian"].detach().cpu().numpy()
    np.testing.assert_allclose(h, ref, atol=1e-8)
    M = hessian_matrix(h)
    assert float((M - M.T).abs().max()) < 1e-6
    # forces still fine afterwards (the Hessian call leaves no state behind)
    atoms.calc = calc
    f = atoms.get_forces()
    np.testing.assert_allclose(
        f, model(data, compute_force=True)["forces"].detach().cpu().numpy(), atol=1e-8
    )

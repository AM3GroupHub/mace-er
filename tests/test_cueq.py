"""cuEquivariance for MACEER.

Pinned: e3nn -> cuEquivariance -> e3nn is exact to round-off for one and two
layers, short-range and long-range models, two heads with a charge-head map
and a trained charge filter; runtime state survives; the caller's default
dtype is restored; the product block's cuEquivariance path runs no
``nonzero``; the calculator, the MD engine (parity and its download budget)
and the training CLI (``--enable_cueq True`` trains with the kernels and
saves e3nn models) all take cuEquivariance models; a pickled cuEquivariance
model (broken by pickling in cuequivariance-torch 0.12) is rebuilt on load,
and a deep copy (broken the same way) keeps its fused convolution, which the
engine's copy on a second GPU needs.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from mace_er import cueq
from tests.engine_fixture import DEVICE, atoms_of, build, engine_batch, frame, frame_np

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not cueq.available(), reason="cuEquivariance is not installed"),
]


def _data(dtype=torch.float64, heads=("Default",), head_names=None):
    return engine_batch(
        *frame(n_mol=16, box=14.0), heads=heads, head_names=head_names, dtype=dtype
    )


def _compare(a, b, keys, atol):
    for key in keys:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=atol, msg=key)


@pytest.mark.parametrize(
    "layers,local", [(1, False), (2, False), (2, True)], ids=["1", "2", "2local"]
)
@pytest.mark.parametrize("long_range", [True, False])
def test_round_trip_is_exact_in_float64(layers, local, long_range):
    if local and not long_range:
        pytest.skip("a plain ScaleShiftMACE cannot run the local block (no envelope)")
    model = build(long_range=long_range, layers=layers, local=local)
    data = _data()
    ref = model(dict(data), compute_force=True, compute_stress=True)
    fast = cueq.to_cueq(model)
    assert cueq.is_cueq(fast) and not cueq.is_cueq(model)
    keys = ["energy", "forces", "stress"] + (
        ["charges", "energy_long_range"] if long_range else []
    )
    _compare(
        fast(dict(data), compute_force=True, compute_stress=True), ref, keys, 1e-10
    )
    back = cueq.to_e3nn(fast)
    assert not cueq.is_cueq(back) and type(back) is type(model)
    _compare(
        back(dict(data), compute_force=True, compute_stress=True), ref, keys, 1e-10
    )
    assert next(back.parameters()).device == next(model.parameters()).device


def test_float32():
    model = build().float()
    data = _data(torch.float32)
    ref = model(dict(data), compute_force=True)
    out = cueq.to_cueq(model)(dict(data), compute_force=True)
    scale = float(ref["forces"].abs().max())
    assert float((out["forces"] - ref["forces"]).abs().max()) <= 1e-5 * scale
    torch.testing.assert_close(out["charges"], ref["charges"], rtol=0, atol=1e-6)


def test_heads_map_filter_and_runtime_state_survive():
    heads = ("dft", "mace")
    model = build(heads=heads)
    q = model(dict(_data(heads=heads, head_names=["dft"])), compute_force=False)[
        "charges"
    ]
    lr = copy.deepcopy(model.lr_arguments)
    c_t = float(q.abs().median())
    lr.update(charge_head_map={"mace": "dft"}, charge_filter=[c_t, 0.5 * c_t])
    model = build(heads=heads, lr_arguments=lr)
    model.set_long_range(method="ewald", accuracy=1e-8)
    model.set_charge_filter(False)
    data = _data(heads=heads, head_names=["mace"])
    ref = model(dict(data), compute_force=True)
    fast = cueq.to_cueq(model)
    assert fast.lr_settings.reciprocal["method"] == "ewald"
    assert fast.effective_charge_filter is None
    assert fast.lr_settings.charge_head_map == {"mace": "dft"}
    _compare(
        fast(dict(data), compute_force=True),
        ref,
        ["energy", "forces", "charges"],
        1e-10,
    )


def test_the_default_dtype_is_restored():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        cueq.to_cueq(build())
        assert torch.get_default_dtype() == torch.float32
    finally:
        torch.set_default_dtype(before)


def test_the_product_path_runs_no_nonzero():
    """Profiled on the engine's graph forward: the batched forward's long-range
    term classifies graphs with nonzero by design, the engine does not."""
    from torch.profiler import ProfilerActivity, profile

    from mace_er.nvalchemi import EngineModel

    engine = EngineModel(cueq.to_cueq(build()))
    data = _data()
    send, recv = data["edge_index"]
    edge_vec = (
        data["positions"][send] - data["positions"][recv] - data["shifts"]
    ).detach()
    node_type = data["node_attrs"].argmax(1)
    engine.forward_graph(node_type, data["edge_index"], edge_vec)
    # CUDA too: under torch 2.15 a CPU-only profile leaves the profiler unable to
    # record CUDA events for the rest of the process, which empties the download
    # counts of later tests (engine_fixture.count_syncs).
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        engine.forward_graph(node_type, data["edge_index"], edge_vec)
    assert "aten::nonzero" not in {e.name for e in prof.events()}


def test_a_pickled_cueq_model_is_rebuilt_on_load(tmp_path):
    """cuequivariance-torch 0.12 models break when pickled; mace-er repairs them."""
    from mace_er.ase import LongRangeCalculator
    from mace_er.nvalchemi import load_model

    model = build()
    path = tmp_path / "fast.model"
    torch.save(cueq.to_cueq(model), path)
    data = _data()
    ref = model(dict(data), compute_force=True)
    loaded = load_model(str(path), device=DEVICE)
    assert cueq.is_cueq(loaded)
    _compare(
        loaded(dict(data), compute_force=True),
        ref,
        ["energy", "forces", "charges"],
        1e-10,
    )
    coord, atype, cell = frame(n_mol=16, box=14.0)
    atoms = atoms_of(coord, atype, cell)
    atoms.calc = LongRangeCalculator(
        model_paths=str(path), device="cuda", default_dtype="float64"
    )
    assert atoms.get_potential_energy() == pytest.approx(float(ref["energy"]), abs=1e-9)


def test_a_copy_keeps_the_fused_convolution():
    model = build()
    data = _data()
    ref = model(dict(data), compute_force=True)
    copied = cueq.copy_model(cueq.to_cueq(model))
    _compare(
        copied(dict(data), compute_force=True),
        ref,
        ["energy", "forces", "charges"],
        1e-10,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
def test_the_md_engine_on_two_gpus():
    from mace_er.nvalchemi import DistributedEvaluator

    model = build()
    other = next(
        torch.device(f"cuda:{k}")
        for k in range(torch.cuda.device_count())
        if k != DEVICE.index
    )
    c, a, h = frame_np(n_mol=16, box=14.0)
    out = {}
    for name, m in (("e3nn", model), ("cueq", cueq.to_cueq(model))):
        ev = DistributedEvaluator(
            m, a, h, devices=[DEVICE, other], memory_headroom=None
        )
        e, f = ev(c)
        out[name] = (e, f.cpu().numpy().copy())
    assert out["cueq"][0] == pytest.approx(out["e3nn"][0], abs=1e-9)
    np.testing.assert_allclose(out["cueq"][1], out["e3nn"][1], atol=1e-10)


def test_the_calculator(tmp_path):
    from mace_er.ase import LongRangeCalculator

    model = build()
    path = tmp_path / "m.model"
    torch.save(model, path)
    coord, atype, cell = frame(n_mol=16, box=14.0)
    atoms = atoms_of(coord, atype, cell)
    results = {}
    for flag in (False, True):
        a = atoms.copy()
        a.calc = LongRangeCalculator(
            model_paths=str(path),
            device="cuda",
            default_dtype="float64",
            enable_cueq=flag,
        )
        results[flag] = (
            a.get_potential_energy(),
            a.get_forces(),
            a.calc.results["charges"],
        )
        assert cueq.is_cueq(a.calc.models[0]) is flag
    assert results[True][0] == pytest.approx(results[False][0], abs=1e-9)
    np.testing.assert_allclose(results[True][1], results[False][1], atol=1e-10)
    np.testing.assert_allclose(results[True][2], results[False][2], atol=1e-12)


@pytest.mark.parametrize("local", [False, True], ids=["one_layer", "local"])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("padding", ["compact", "masked"])
def test_the_md_engine(n, padding, local):
    from mace_er.nvalchemi import DistributedEvaluator

    model = build(layers=2, local=True) if local else build()
    c, a, h = frame_np(n_mol=16, box=14.0)
    out = {}
    for name, m in (("e3nn", model), ("cueq", cueq.to_cueq(model))):
        ev = DistributedEvaluator(
            m, a, h, devices=[DEVICE] * n, compute_virial=True, edge_padding=padding,
            memory_headroom=None,
        )  # fmt: skip
        e, f = ev(c)
        out[name] = (e, f.cpu().numpy().copy(), ev.virial.copy())
    assert out["cueq"][0] == pytest.approx(out["e3nn"][0], abs=1e-9)
    np.testing.assert_allclose(out["cueq"][1], out["e3nn"][1], atol=1e-10)
    np.testing.assert_allclose(out["cueq"][2], out["e3nn"][2], atol=1e-9)


@pytest.mark.parametrize("padding,budget", [("compact", 2), ("masked", 1)])
def test_the_md_engine_download_budget(padding, budget):
    from mace_er.nvalchemi import DistributedEvaluator
    from tests.engine_fixture import assert_downloads, count_syncs, sync_system

    x, a, h = sync_system()
    ev = DistributedEvaluator(
        cueq.to_cueq(build()), a, h, devices=[DEVICE], memory_headroom=None,
        compute_virial=True, edge_padding=padding,
    )  # fmt: skip
    assert_downloads(count_syncs(ev, x), budget)


@pytest.mark.gpu
def test_training_with_enable_cueq(tmp_path):
    """Trains with the kernels, saves e3nn; build_evaluator(enable_cueq=True) runs it fast."""
    import ase.io

    from mace_er.nvalchemi import build_evaluator
    from tests.paths import WATER20
    from tests.training_cli import eval_rows, run_train

    work = tmp_path / "work"
    result = run_train(
        work, "--max_num_epochs", "1", "--enable_cueq", "True", "--num_interactions", "1",
        name="cq",
    )  # fmt: skip
    log = result.stdout + result.stderr
    assert result.returncode == 0, log[-4000:]
    assert "Converting MACEER to cuEquivariance for training" in log
    assert "saved as e3nn" in log
    model = torch.load(work / "cq.model", weights_only=False, map_location="cpu").to(
        DEVICE
    )
    assert not cueq.is_cueq(model)
    atoms = ase.io.read(WATER20, index=0)
    plain = build_evaluator(
        str(work / "cq.model"), atoms, memory_headroom=None, enable_cueq=False
    )
    fast = build_evaluator(
        str(work / "cq.model"), atoms, memory_headroom=None, enable_cueq=True
    )
    assert cueq.is_cueq(fast.model.model) and not cueq.is_cueq(plain.model.model)
    e1, f1 = plain(atoms.get_positions())
    f1 = f1.clone()
    e2, f2 = fast(atoms.get_positions())
    assert e2 == pytest.approx(e1, abs=1e-9)
    torch.testing.assert_close(f2, f1, rtol=0, atol=1e-10)
    assert eval_rows(work)
    # the checkpoint (cuEquivariance layout) restarts with the flag
    again = run_train(
        work, "--max_num_epochs", "2", "--enable_cueq", "True", "--num_interactions", "1",
        "--restart_latest", name="cq",
    )  # fmt: skip
    assert again.returncode == 0, (again.stdout + again.stderr)[-4000:]


def test_only_cueq_is_refused_for_maceer():
    import argparse

    from mace_er.register import alias_model_args

    with pytest.raises(ValueError, match="only_cueq") as refused:
        alias_model_args(
            argparse.Namespace(
                model="MACEER", only_cueq=True, enable_cueq=True, lr_arguments=None
            )
        )
    # only an e3nn model is written; it is rebuilt with cuEquivariance on load
    assert "e3nn model" in str(refused.value) and "_cueq model" not in str(
        refused.value
    )
    args = alias_model_args(
        argparse.Namespace(
            model="MACEER", only_cueq=False, enable_cueq=True, lr_arguments=None
        )
    )
    assert args.enable_cueq is False and args.mace_er_cueq is True

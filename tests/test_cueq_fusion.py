"""The fused cuEquivariance convolution on every CUDA device.

MACE's e3nn -> cuEquivariance converter fuses the convolution only for the
device string ``"cuda"`` itself, so a model loaded on ``"cuda:0"`` or
``"cuda:1"`` used to run unfused, 1.4-1.6x slower with 2.5x the memory on a
29,160-atom cell. Pinned here: ``load_model``, the ASE calculator and
``as_requested`` (the MD engine's path for a model in memory) give the same
nonzero number of fused convolutions on ``"cuda"``, ``"cuda:0"`` and
``"cuda:1"``; the MD engine's copy of the model for a second GPU stays fused;
the model sits on the requested GPU; the caller's current device is
unchanged; energies and forces match the e3nn model to round-off.

cuEquivariance's kernels run on the current CUDA device (an illegal memory
address on GPU 1 otherwise), so every evaluation on a GPU runs with that GPU
current, as the MD engine does.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from mace_er import cueq
from tests.engine_fixture import atoms_of, build, engine_batch, frame

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    pytest.mark.skipif(not cueq.available(), reason="cuEquivariance is not installed"),
]

TWO_GPUS = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs")
DEVICES = ["cuda", "cuda:0", pytest.param("cuda:1", marks=TWO_GPUS)]
# A two-layer local stack: MACE's first interaction and mace_er's local block.
LAYERS = 2


def _model():
    return build(layers=LAYERS, local=True, device=torch.device("cuda", 0))


def _save(model, tmp_path):
    path = tmp_path / "e3nn.model"
    torch.save(model, path)
    return str(path)


@contextlib.contextmanager
def _current(index: int):
    """GPU ``index`` current for the block; the previous one restored after."""
    before = torch.cuda.current_device()
    torch.cuda.set_device(index)
    try:
        yield
    finally:
        torch.cuda.set_device(before)


def _home(model) -> torch.device:
    return next(model.parameters()).device


def _evaluate(model):
    """Energy and forces of a 16-molecule water box, on the model's GPU with it current."""
    device = _home(model)
    data = engine_batch(*frame(n_mol=16, box=14.0), device=device, dtype=torch.float64)
    with torch.cuda.device(device):
        out = model(dict(data), compute_force=True)
    return {key: out[key].detach().to("cpu") for key in ("energy", "forces")}


def _expected_gpu(device: str) -> torch.device:
    d = torch.device(device)
    return torch.device(
        "cuda", torch.cuda.current_device() if d.index is None else d.index
    )


@pytest.mark.parametrize("target", DEVICES)
def test_load_model_fuses_on_every_cuda_device(tmp_path, target):
    from mace_er.io import load_model

    model = _model()
    path = _save(model, tmp_path)
    before = torch.cuda.current_device()
    loaded = load_model(path, device=target)
    assert torch.cuda.current_device() == before
    assert cueq.is_cueq(loaded)
    assert cueq.fused_convolutions(loaded) == LAYERS
    assert _home(loaded) == _expected_gpu(target)
    ref, out = _evaluate(model), _evaluate(loaded)
    for key in ref:
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10, msg=key)


@TWO_GPUS
@pytest.mark.parametrize("current,target", [(0, "cuda:1"), (1, "cuda:0"), (1, "cuda")])
def test_the_current_device_is_kept(tmp_path, current, target):
    from mace_er.io import load_model

    path = _save(_model(), tmp_path)
    with _current(current):
        loaded = load_model(path, device=target)
        assert torch.cuda.current_device() == current
        assert _home(loaded) == _expected_gpu(target)
    assert cueq.fused_convolutions(loaded) == LAYERS


@pytest.mark.parametrize("index", [0, pytest.param(1, marks=TWO_GPUS)])
def test_as_requested_fuses_a_model_in_memory(index):
    """The model's own device carries an index (``as_requested`` with no device)."""
    model = build(layers=LAYERS, local=True, device=torch.device("cuda", index))
    assert str(_home(model)) == f"cuda:{index}"
    before = torch.cuda.current_device()
    fast = cueq.as_requested(model, None)
    assert torch.cuda.current_device() == before
    assert cueq.fused_convolutions(fast) == LAYERS
    assert _home(fast) == torch.device("cuda", index)
    ref, out = _evaluate(model), _evaluate(fast)
    for key in ref:
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10, msg=key)


@TWO_GPUS
def test_build_evaluator_fuses_a_model_in_memory_on_the_second_gpu():
    from mace_er.nvalchemi import build_evaluator

    model = build(device=torch.device("cuda", 1))
    atoms = atoms_of(*frame(n_mol=16, box=14.0))
    with _current(1):
        ev = build_evaluator(model, atoms, memory_headroom=None)
    assert cueq.fused_convolutions(ev.model.model) == 1
    assert _home(ev.model.model) == torch.device("cuda", 1)


@TWO_GPUS
def test_the_engine_copy_on_the_second_gpu_is_fused():
    """``device_replicas`` copies the fused model to the second GPU, still fused."""
    from mace_er.nvalchemi import build_evaluator
    from mace_er.nvalchemi.driver import device_replicas

    model = build(layers=LAYERS, local=True, device=torch.device("cuda", 0))
    atoms = atoms_of(*frame(n_mol=16, box=14.0))
    with _current(0):
        ev = build_evaluator(model, atoms, memory_headroom=None)
        replicas = device_replicas(ev.model, ["cuda:0", "cuda:1"])
    for index in (0, 1):
        replica = replicas[torch.device("cuda", index)]
        assert cueq.fused_convolutions(replica.model) == LAYERS
        assert _home(replica.model) == torch.device("cuda", index)


@pytest.mark.parametrize("target", DEVICES)
def test_the_calculator_fuses_on_every_cuda_device(tmp_path, target):
    from mace_er.ase import LongRangeCalculator

    path = _save(_model(), tmp_path)
    calc = LongRangeCalculator(model_paths=path, device=target, default_dtype="float64")
    assert cueq.fused_convolutions(calc.models[0]) == LAYERS
    assert _home(calc.models[0]) == _expected_gpu(target)


def test_back_to_e3nn_from_a_fused_model():
    """The fused model converts back exactly (``rebuild`` of a pickled model goes this way)."""
    model = _model()
    fast = cueq.to_cueq(model)
    assert cueq.fused_convolutions(fast) == LAYERS
    back = cueq.to_e3nn(fast)
    assert not cueq.is_cueq(back) and cueq.fused_convolutions(back) == 0
    ref, out = _evaluate(model), _evaluate(back)
    for key in ref:
        torch.testing.assert_close(out[key], ref[key], rtol=0, atol=1e-10, msg=key)

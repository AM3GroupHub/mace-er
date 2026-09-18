"""pytest configuration for mace-lr.

The first statement is ``import mace``: ``mace/__init__.py`` sets
``TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1``, without which ``e3nn.o3`` (its
``_wigner.py`` torch.loads ``constants.pt`` at import) cannot be imported under
torch >= 2.6 (PLAN.md, Phase 0). Keep it first; the ``isort: off`` marker
stops ruff from moving it.

Fixtures
--------
device       parametrised over "cpu" and, when available, "cuda"; restrict with
             ``--device cpu`` / ``--device cuda``.
dtype        float64 and float32.
nondet_tol   tolerance for gradcheck/gradgradcheck through warp kernels that
             accumulate with atomic adds (PLAN.md T1.7).
repo_root    path of the checkout (for scripts/ and examples/).
Markers: ``gpu`` (skipped without CUDA), ``slow`` (needs ``--runslow``).
"""

# isort: off
import mace  # noqa: F401  -- must stay first, see the module docstring

import mace_lr  # noqa: F401  -- registers the MACELR patches before any test module binds MACE names

# isort: on
from pathlib import Path

import pytest
import torch

# MACE builds AtomicData in torch's default dtype; every model-level gate in
# this suite is float64 (the CLI does the same via --default_dtype float64).
torch.set_default_dtype(torch.float64)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="also run slow tests"
    )
    parser.addoption(
        "--device",
        action="store",
        default=None,
        choices=("cpu", "cuda"),
        help="restrict the `device` fixture (default: cpu, plus cuda when available)",
    )


def _devices(config) -> list[str]:
    forced = config.getoption("--device")
    if forced:
        return [forced]
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def pytest_generate_tests(metafunc):
    if "device" in metafunc.fixturenames:
        metafunc.parametrize("device", _devices(metafunc.config), scope="session")


def pytest_collection_modifyitems(config, items):
    skip_slow = pytest.mark.skip(reason="slow test; pass --runslow")
    skip_gpu = pytest.mark.skip(reason="no CUDA device available")
    for item in items:
        if "slow" in item.keywords and not config.getoption("--runslow"):
            item.add_marker(skip_slow)
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(skip_gpu)


@pytest.fixture(params=[torch.float64, torch.float32], ids=["f64", "f32"])
def dtype(request):
    return request.param


@pytest.fixture
def nondet_tol() -> float:
    """gradcheck/gradgradcheck nondeterminism tolerance for warp atomic-add kernels."""
    return 1e-8


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]

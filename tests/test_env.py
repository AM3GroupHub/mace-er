"""The environment mace-er is pinned to.

Covers versions, CUDA/warp agreement, the electrostatics import, the
mace-before-e3nn import order, and runs the environment smoke test
(``mace_er.cli.env_smoke``) on every device the `device` fixture provides.
"""

import importlib.metadata as metadata
import os
import subprocess

import mace
import pytest
import torch

from tests.paths import PY, REPO


def _vtuple(version: str) -> tuple[int, ...]:
    core = version.split("+")[0]
    return tuple(
        int("".join(c for c in p if c.isdigit()) or 0) for p in core.split(".")[:3]
    )


def _run(code_or_args, timeout=900):
    args = (
        [PY, "-c", code_or_args]
        if isinstance(code_or_args, str)
        else [PY, *code_or_args]
    )
    return subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, cwd=REPO
    )


# --- versions -----------------------------------------------------------------


def test_mace_version_pinned():
    assert mace.__version__ == "0.3.15"


def test_dependency_versions():
    assert _vtuple(torch.__version__) >= (2, 8, 0), torch.__version__
    nv = metadata.version("nvalchemi-toolkit-ops")
    assert (0, 5, 0) <= _vtuple(nv) < (0, 7, 0), nv
    warp = metadata.version("warp-lang")
    assert _vtuple(warp) >= (1, 16, 0), warp
    assert metadata.version("e3nn") == "0.4.4"


def test_mace_er_importable_and_guarded():
    import mace_er

    assert mace_er.__version__
    assert "0.3.15" in mace_er.SUPPORTED_MACE_VERSIONS
    mace_er.check_environment()  # must not raise in the target env


@pytest.mark.parametrize(
    "version, ok",
    [
        ("0.4.1", False),
        ("0.5.0", True),
        ("0.5.3+cu130", True),
        ("0.6.0", True),
        ("0.7.0", False),
    ],
)
def test_toolkit_ops_version_guard(monkeypatch, version, ok):
    """pyproject pins nvalchemi-toolkit-ops >= 0.5.0, < 0.7 and the import guard agrees."""
    import importlib.metadata

    import mace_er

    real = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: version if name == "nvalchemi-toolkit-ops" else real(name),
    )
    monkeypatch.delenv("MACE_ER_ALLOW_VERSION", raising=False)
    if ok:
        mace_er.check_environment()
    else:
        with pytest.raises(ImportError, match="nvalchemi-toolkit-ops"):
            mace_er.check_environment()


# --- the electrostatics package ------------------------------------------------


def test_electrostatics_modules_import():
    import nvalchemiops.torch.interactions.electrostatics.ewald as ewald
    import nvalchemiops.torch.interactions.electrostatics.k_vectors as k_vectors
    import nvalchemiops.torch.interactions.electrostatics.pme as pme
    import nvalchemiops.torch.interactions.electrostatics.slab as slab

    assert callable(ewald.ewald_reciprocal_space)
    assert callable(pme.pme_reciprocal_space)
    assert callable(k_vectors.generate_k_vectors_ewald_summation)
    assert callable(slab.compute_slab_correction)


# --- import order -------------------------------------------------------------


def test_mace_sets_weights_only_env_var():
    assert os.environ.get("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD") == "1"


def test_mace_then_e3nn_import_order_in_fresh_interpreter():
    result = _run("import mace, e3nn, nvalchemiops, mace_er; print('ok')")
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")


def test_mace_er_imports_mace_before_e3nn():
    # `import mace_er` must have imported mace before anything imports e3nn.o3;
    # e3nn.o3 is imported here afterwards (mace_er does not need it yet), which
    # must succeed because mace already set TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD.
    code = (
        "import mace_er, sys\n"
        "from e3nn import o3\n"
        "mods = list(sys.modules)\n"
        "assert mods.index('mace') < mods.index('e3nn.o3'), 'e3nn.o3 before mace'\n"
        "print('ok')\n"
    )
    result = _run(code)
    assert result.returncode == 0, result.stderr[-3000:]
    assert result.stdout.strip().endswith("ok")


def test_e3nn_o3_needs_the_env_var_mace_sets():
    """Documents the hazard the import-order rule guards against.

    e3nn 0.4.4's ``o3/_wigner.py`` calls ``torch.load(constants.pt)`` without
    ``weights_only=False``; under torch >= 2.6 that fails unless
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 is set first (which ``import mace`` does).
    If the bare import ever starts working (e3nn or torch fixed it), this test
    skips with a note so the rule can be relaxed deliberately.
    """
    env = {
        k: v for k, v in os.environ.items() if k != "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    }
    bare = subprocess.run(
        [PY, "-c", "from e3nn import o3"],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=REPO,
    )
    with_mace = subprocess.run(
        [PY, "-c", "import mace; from e3nn import o3; print('ok')"],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=REPO,
    )
    assert with_mace.returncode == 0, with_mace.stderr[-3000:]
    if bare.returncode == 0:
        pytest.skip(
            "e3nn.o3 now imports without the env var; the import-order rule can be relaxed"
        )
    assert "weights_only" in bare.stderr, bare.stderr[-3000:]


# --- GPU ----------------------------------------------------------------------


@pytest.mark.gpu
def test_cuda_visible_to_torch_and_warp():
    import warp as wp

    assert torch.cuda.is_available()
    wp.init()
    dev = wp.get_device("cuda:0")
    assert dev.is_cuda
    major, minor = torch.cuda.get_device_capability(0)
    assert dev.arch == major * 10 + minor, (dev.arch, major, minor)
    if torch.cuda.get_device_name(0) == "NVIDIA GB10":
        assert dev.arch == 121  # the GB10 the package is developed on


# --- the smoke script ---------------------------------------------------------


def test_env_smoke_script(device):
    result = _run(["-m", "mace_er.cli.env_smoke", "--device", device], timeout=1800)
    assert result.returncode == 0, (
        "env_smoke failed\n--- stdout ---\n"
        + result.stdout[-4000:]
        + "\n--- stderr ---\n"
        + result.stderr[-4000:]
    )
    assert "ALL CHECKS PASSED" in result.stdout

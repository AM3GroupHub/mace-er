# Installation

```bash
pip install mace-er
```

pip brings `mace-torch==0.3.15`, `nvalchemi-toolkit-ops`, `warp-lang` and
`e3nn`, and a `torch` wheel from PyPI if the environment has none. A `torch`
≥ 2.8 that is already installed is kept, so to use a particular CUDA build,
install it first and mace-er second. mace-er is developed with torch 2.11 +
CUDA 13 on an NVIDIA GB10 (aarch64); release 0.1.0 was also tested there with
the newest versions pip installed on 2026-12-07 (torch 2.15.0, warp-lang
1.20.0, numpy 2.5.5).

For development, from a clone, with the test packages:

```bash
pip install -e ".[test]"
pip check
```

To leave an existing environment exactly as it is, install the dependencies
yourself and add mace-er alone with `pip install -e . --no-deps`.

## Why these versions

| package | version | why |
|---|---|---|
| `mace-torch` | 0.3.15 exactly | mace-er hooks into named functions of this release; `import mace_er` refuses other versions |
| `nvalchemi-toolkit-ops` | ≥ 0.5.0, < 0.7 | 0.5.0 brings the L-BFGS and coupled coordinate-cell kernels the relaxations run on, and a row-convention `stress_to_cell_force`; 0.3.x has no electrostatics package, cannot double-backward (no force training) and silently drops the reciprocal sum at spline orders 5–6 |
| `warp-lang` | ≥ 1.16, < 2 | nvalchemi-toolkit-ops 0.5.0 needs ≥ 1.16; developed with 1.17.0 on CUDA 13 drivers |
| `torch-pme` | 0.5.0 | tests only: an independent Ewald/PME cross-check |

## Optional: cuEquivariance

NVIDIA's cuEquivariance kernels make MACE (and MACEER) 1.2–5.6× faster on a
GB10, more for larger systems and two interaction layers. Wheels exist for
aarch64 and CUDA 13; they run on the GB10 (sm_121).

```bash
pip install "mace-er[cueq]"        # CUDA 13
pip install "mace-er[cueq-cu12]"   # CUDA 12
```

(cuequivariance 0.12.0.) The ops are NVIDIA-proprietary binaries; everything
works without them. See [training.md](training.md#cuequivariance)
and [md.md](md.md#cuequivariance).

## Check the environment

```bash
mace_er_env_smoke --device cuda
mace_er_env_smoke --device cpu
pytest tests/test_env.py -q   # from a clone
```

The smoke test checks the imports, compares PME with a pure-torch Ewald
oracle (agreement to ~1e-7 relative at order 6), runs a force-loss double
backward and times the first GPU call (warp compiles its kernels once, a few
seconds with an empty cache).

## Importing

```python
import mace_er  # registers MACEER with MACE (import it before loading a .model)
from mace_er.model import MACEER
```

`import mace_er` must come before `torch.load` of a MACEER `.model` file;
`LongRangeCalculator`, the CLIs and the MD engine do it for you. Set
`MACE_ER_NO_PATCH=1` to import the package without touching MACE.

## Not supported

- other `mace-torch` releases (0.3.16 support is planned);
- LAMMPS: the warp kernels cannot be TorchScripted and MACE's ML-IAP path
  passes no cell; use the GPU MD engine ([md.md](md.md));
- `--enable_oeq` and `--only_cueq` for MACEER models (`--enable_cueq True`
  works; [training.md](training.md#cuequivariance)).

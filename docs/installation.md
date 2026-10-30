# Installation

mace-lr installs into an environment that already has `mace-torch==0.3.15`
and a CUDA build of `torch` (developed with torch 2.11 + CUDA 13 on an NVIDIA
GB10, aarch64). The install only adds packages; torch and MACE are left as
they are.

```bash
conda activate mace
pip install "nvalchemi-toolkit-ops==0.5.0" "warp-lang==1.17.0" "torch-pme==0.5.0" pytest
pip install -e . --no-deps
pip check
```

`--no-deps` is deliberate: the versions are recorded in `pyproject.toml`, but
pip should not try to re-resolve a CUDA `torch` wheel it did not install.

## Why these versions

| package | version | why |
|---|---|---|
| `mace-torch` | 0.3.15 exactly | mace-lr hooks into named functions of this release; `import mace_lr` refuses other versions |
| `nvalchemi-toolkit-ops` | ≥ 0.5.0, < 0.6 | 0.5.0 brings the L-BFGS and coupled coordinate-cell kernels the relaxations run on, and a row-convention `stress_to_cell_force`; 0.3.x has no electrostatics package, cannot double-backward (no force training) and silently drops the reciprocal sum at spline orders 5–6 |
| `warp-lang` | 1.17.0 | nvalchemi-toolkit-ops 0.5.0 needs ≥ 1.16; runs on CUDA 13 drivers |
| `torch-pme` | 0.5.0 | tests only: an independent Ewald/PME cross-check |

## Optional: cuEquivariance

NVIDIA's cuEquivariance kernels make MACE (and MACELR) 1.2–5.6× faster on a
GB10, more for larger systems and two interaction layers. Wheels exist for
aarch64 and CUDA 13; they run on the GB10 (sm_121).

```bash
pip install "cuequivariance==0.12.0" "cuequivariance-torch==0.12.0" "cuequivariance-ops-torch-cu13==0.12.0"
```

(`-cu12` instead of `-cu13` for CUDA 12.) The ops are NVIDIA-proprietary
binaries; everything works without them. See [training.md](training.md#cuequivariance)
and [md.md](md.md#cuequivariance).

## Check the environment

```bash
python scripts/env_smoke.py --device cuda
python scripts/env_smoke.py --device cpu
pytest tests/test_env.py -q
```

The smoke test checks the imports, compares PME with a pure-torch Ewald
oracle (agreement to ~1e-7 relative at order 6), runs a force-loss double
backward and times the first GPU call (warp compiles its kernels once, a few
seconds with an empty cache).

## Importing

```python
import mace_lr  # registers MACELR with MACE (import it before loading a .model)
from mace_lr.model import MACELR
```

`import mace_lr` must come before `torch.load` of a MACELR `.model` file;
`LongRangeCalculator`, the CLIs and the MD engine do it for you. Set
`MACE_LR_NO_PATCH=1` to import the package without touching MACE.

## Not supported

- other `mace-torch` releases (0.3.16 support is planned);
- LAMMPS: the warp kernels cannot be TorchScripted and MACE's ML-IAP path
  passes no cell; use the GPU MD engine ([md.md](md.md));
- `--enable_oeq` and `--only_cueq` for MACELR models (`--enable_cueq True`
  works; [training.md](training.md#cuequivariance)).

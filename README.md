# mace-lr

Long-range electrostatics for **MACE**, computed with NVIDIA's PME
implementation (`nvalchemi-toolkit-ops`, import name `nvalchemiops`) from
latent per-atom charges and trained jointly with the short-range model. The
MACE counterpart of [deepmd-lr](https://github.com/AM3GroupHub/deepmd-lr):
same energy split, same conventions, same tests where they transfer.

This is a **plugin package, not a fork** of MACE. It targets a stock
`pip install mace-torch==0.3.15` and patches nothing on disk; see
[`upstream/README.md`](upstream/README.md) for what an upstream PR would change.

The design is in [`PLAN.md`](PLAN.md); the fixed conventions (energy split,
units, α/mesh rules, stress sign, the PME culling caveat) are in
[`docs/conventions.md`](docs/conventions.md).

## Contents

- [Install](#install) · [Usage](#usage) · [Examples](#examples)
- [Does it apply to your data?](#does-it-apply-to-your-data)
- [Choosing `alpha` and the mesh](#choosing-alpha-and-the-mesh) · [`pme` or `ewald`](#pme-or-ewald)
- [Non-periodic systems](#non-periodic-systems) · [Slabs](#slabs)
- [Several levels of theory](#several-levels-of-theory-multi-head-training)
- [The training schedule](#the-training-schedule) · [What to watch](#what-to-watch) · [Validating](#validating-a-trained-model)
- [Troubleshooting](#troubleshooting) · [Cost](#cost) · [Running MD](#running-md)
- [Tests](#tests) · [Results](#results) · [Status](#status)

## Install

Into a clone of an environment that already has `mace-torch==0.3.15` and a
CUDA-13 `torch` 2.11 (on this machine the `mace` conda env; the clone keeps
it untouched):

```bash
conda create -n mace-lr --clone mace
conda activate mace-lr
pip install "nvalchemi-toolkit-ops==0.4.1" "warp-lang==1.17.0" "torch-pme==0.5.0" pytest pytest-xdist
pip install -e . --no-deps
pip check
```

`--no-deps` is deliberate: the pins are recorded in `pyproject.toml` for
documentation, but the environment is built explicitly (a CUDA-13 aarch64
`torch` from the PyTorch index, which pip should not try to re-resolve).

**Why the upgrade is mandatory.** `nvalchemi-toolkit-ops` 0.3.x has no
electrostatics package, cannot double-backward (so it cannot train on
forces), and silently returns only the self term at spline orders 5–6. 0.4.1
needs `warp-lang >= 1.13`; 1.17.0 with `torch 2.11.0+cu130` is what runs on
the GB10 (sm_121) this project is developed on.

Smoke-test before anything else — it checks the imports, the physics of the
PME term against a pure-torch oracle, double backward, and the first-compile
time (PLAN.md gates T0.1–T0.3):

```bash
python scripts/env_smoke.py --device cuda
python scripts/env_smoke.py --device cpu
pytest tests/test_env.py -q
```

Measured on the GB10 when the environment was built (2026-09-18; full numbers
in [`experiments/phase0/`](experiments/phase0/README.md)): the first PME call
compiles the warp kernels in 3.1 s on the GPU (2.4 s on the CPU backend) with an
empty kernel cache and 0.5 s with a warm one; a 32³ PME evaluation then takes
~2 ms; PME (order 6) agrees with a pure-torch Ewald oracle to 7.8e-8 relative,
the explicit Ewald sum to 1e-15, and a force loss double-backwards to the
charges identically through both. The warp 1.17.0 PyPI wheel is a CUDA 12.9
build and runs on the 13.0 driver; NVIDIA's cu13 GitHub-release wheel is the
documented fallback if that ever changes. The clone is 6.7 GB.

## Usage

*(Phase 3.)* `mace_lr_run_train --model MACELR --lr_arguments long_range.yaml …`
with every stock `mace_run_train` flag unchanged. The `long_range` block is
deepmd-lr's, pasteable:

```yaml
charge_net:  {type: copy_readouts, charge_scale: 0.1}
reciprocal:  {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
```

## Examples

*(Phases 3–6: `examples/01-bulk`, `02-molecules`, `03-slab`, `04-multi-head`,
`05-finetune-foundation`.)*

## Does it apply to your data?

*(Phase 3: `mace_lr_headroom` — the RMS Coulomb force from atoms beyond
`r_max` relative to the label force RMS, computed before spending GPU time.)*

## Choosing `alpha` and the mesh

See [`docs/conventions.md`](docs/conventions.md#choosing-α-and-the-mesh).
Short form: `erfc(α · r_max) ≲ 1e-3` with MACE's per-layer `r_max`
(6 Å → 0.40, 5 Å → 0.48, 4 Å → 0.60); mesh spacing `≤ min(1.0 Å, 1/(2α))`,
fixed `mesh_dimensions` preferred; spline order 6; validate the mesh with the
explicit k-sum on that very mesh.

## `pme` or `ewald`

Both evaluate the same reciprocal sum minus the self term. `pme` is
O(N log N) and is the training backend; `ewald` is the exact oracle used to
check a mesh and in tests. On the GB10 the explicit sum is never faster than
PME (207 vs 20 ms at 2048 atoms).

## Non-periodic systems

*(Phase 1/6.)* Graphs with `pbc = FFF` get the infinite-volume limit of the
same split, `½ Σ_{i≠j} q_i q_j erf(α r_ij)/r_ij`, dispatched per graph from
`data["pbc"]`, so periodic and isolated frames can share one batch.

## Slabs

*(Phase 1/6.)* `pbc = TTF` with `slab_correction: true` adds the
Yeh–Berkowitz term; `slab_open_axis_length` fixes the open-axis cell length
(MACE inflates it for the neighbour list). Require `L_vac ≥ 1.5 L_∥`.

## Several levels of theory (multi-head training)

*(Phase 3/6.)* One latent charge set per head, α shared; `heads_enabled`
masks the long-range term for heads whose data must not carry it
(`pt_head` replay data by default).

## The training schedule

*(Phase 4/5.)* Plan A: joint from scratch, `charge_scale: 0.1`. Plan B:
graft onto a trained short-range MACE or a foundation model with a fresh
charge head, `charge_scale: 0.01`.

## What to watch

*(Phase 3.)* `lr_share_inter`, `mean|q|`, `max|q|` per epoch from the
`MACELoss` subclass; PME-vs-Ewald `--check-mesh` on the model's actual mesh.

## Validating a trained model

*(Phase 3/5.)* `mace_lr_eval_configs`, `mace_lr_diagnose`, and the
like-for-like SR/LR twin protocol of PLAN.md Phase 5.

## Troubleshooting

*(Filled in as issues are met. Known from planning: zero cell → NaN;
`int64 batch_idx`; a changed `alpha` on `--restart_latest` is refused; the
PME energy/gradient culling caveat in `docs/conventions.md`.)*

## Cost

*(Phase 5/7.)* Planning-session numbers on the GB10, float64, energy +
forces (`create_graph`) + force-loss backward: PME 18.7 ms for 10×192 atoms
at a 10³ mesh (25.5 ms with stress), 8.5 ms in float32; a MACE training step
for 4×192 atoms, 64 channels, L_max 1: 350 ms at 1 layer, 1.73 s at 2 layers.

## Running MD

*(Phase 3.)* `mace_lr.ase.LongRangeCalculator` (an ASE calculator). LAMMPS
is **not supported**: the warp custom ops cannot be TorchScripted and the
ML-IAP path passes no cell. No short-range-only export is shipped either —
the short-range net has learned the `erfc(αr)/r` complement, so a model with
the long-range term stripped is silently wrong physics.

## Convention

The long-range term is the reciprocal-space Ewald sum **minus** the Gaussian
self term (and the neutralising background), in eV; the short-range network
represents the screened real-space part. The bare k-sum counts each
Gaussian's interaction with itself — a smearing artefact, positive-definite in
`q²`, that biases charges toward zero if left in. deepmd-lr adopted this
convention on 2026-09-07; mace-lr uses it from the start.

## Tests

```bash
pytest -q                 # everything, cpu + cuda when available
pytest -q --device cpu    # CPU only (what CI runs)
pytest -q --runslow       # include the slow physics gates
```

Test files follow deepmd-lr's: `test_env` (Phase 0), `test_pme_physics`,
`test_lr_term`, `test_isolated_term` (Phase 1), `test_charge_head`,
`test_joint_model`, `test_pbc_dispatch`, `test_plugin_registration`,
`test_state_dict_keys` (Phase 2), and so on per PLAN.md.

## Results

*(Phase 5: `experiments/water_twin/RESULTS.md`, `experiments/saltmelt/`.)*

## Status

| Phase | | |
|---|---|---|
| 0 | Environment + PME validation, repo bootstrap | **done** (2026-09-18) |
| 1 | Oracles and the long-range term (`LongRangeEnergy`, reciprocal-only, eV) | |
| 2 | Charge head, `MACELR`, registration | |
| 3 | CLI, ASE calculator, training smoke | |
| 4 | Known-limit trainings (synthetic molten salt, α sweep) | |
| 5 | Water benchmark (like-for-like MACE twin; indicative deepmd-lr table) | |
| 6 | Molecules, slabs, foundation fine-tuning, graft | |
| 7 | Hardening and optimisation | |
| 8 | Born charges, external field, charge losses (v2) | |

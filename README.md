# mace-lr

Long-range electrostatics for **MACE**, computed with NVIDIA's PME
implementation (`nvalchemi-toolkit-ops`, import name `nvalchemiops`) from
latent per-atom charges and trained jointly with the short-range model. The
MACE counterpart of [deepmd-lr](https://github.com/AM3GroupHub/deepmd-lr):
same energy split, same conventions, same tests where they transfer.

This is a **plugin package, not a fork** of MACE. It targets a stock
`pip install mace-torch==0.3.15` and patches nothing on disk; see
[`upstream/README.md`](upstream/README.md) for what an upstream PR would change.

The design is in [`PLAN.md`](PLAN.md) and the October 2026 roadmap -- a
strictly local MACE as the short-range model, the deepmd-lr MD engine ported
here -- in [`docs/roadmap-2026-10.md`](docs/roadmap-2026-10.md); the fixed conventions (energy split,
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

Into an environment that already has `mace-torch==0.3.15` and a CUDA-13
`torch` 2.11 (on this machine the `mace` conda env, which is where mace-lr is
installed since 2026-10-08; the install only adds packages and upgrades warp
to 1.17.0):

```bash
conda activate mace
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
in [`experiments/phase0/`](experiments/phase0/README.md), then in a cloned `mace-lr` env): the first PME call
compiles the warp kernels in 3.1 s on the GPU (2.4 s on the CPU backend) with an
empty kernel cache and 0.5 s with a warm one; a 32³ PME evaluation then takes
~2 ms; PME (order 6) agrees with a pure-torch Ewald oracle to 7.8e-8 relative,
the explicit Ewald sum to 1e-15, and a force loss double-backwards to the
charges identically through both. The warp 1.17.0 PyPI wheel is a CUDA 12.9
build and runs on the 13.0 driver; NVIDIA's cu13 GitHub-release wheel is the
documented fallback if that ever changes.

## Usage

The model class is `mace_lr.model.MACELR`, a `ScaleShiftMACE` with a second
set of readouts predicting one latent charge per atom (and per head), an exact
projection onto each graph's `total_charge`, and the reciprocal-space term
added after `scale_shift`. It takes ScaleShiftMACE's keyword arguments plus
`lr_arguments`, the deepmd-lr `long_range` block:

```yaml
charge_net:  {type: copy_readouts, charge_scale: 0.1}     # default; or {type: mlp, neuron: [64, 64]}
reciprocal:  {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
heads_enabled: {pt_head: false}                            # optional (pt_head is off by default)
```

`alpha: auto` resolves to `round(2.4 / r_max, 2)`; an alpha that leaves more
than 1 % of `erfc(α r_max)` to the network is refused. Outputs add `charges`,
`charges_raw`, `energy_short_range`, `energy_long_range` (= `lr_energy`) and
`node_lr_energy` to MACE's; `node_energy` includes the long-range part.
Forces, virials and stress come from MACE's own autograd machinery and include
the electrostatics (upstream `MACELES` drops the long-range virial).

`import mace_lr` registers the class with a stock `mace-torch` 0.3.15: the
patched `_build_model` returns a MACELR when `args.lr_arguments` is set,
`extract_config_mace_model` learns to serialise `lr_arguments` (so
`extract_model`, `remove_pt_head` and `mace_eval_configs` work), and the
optimizer gets a `charge_readouts` group.

Training is stock `mace_run_train` behind a thin wrapper:

```bash
mace_lr_run_train --name water --model MACELR --lr_arguments long_range.yaml \
  --train_file train.xyz --valid_fraction 0.1 --E0s average --r_max 6.0 \
  --num_interactions 2 --num_channels 64 --max_L 1 --batch_size 4 \
  --loss weighted --energy_weight 1 --forces_weight 100 --default_dtype float64 --device cuda
```

Every other `mace_run_train` flag works unchanged (`--restart_latest`, `--ema`,
`--swa`, `--heads`, `--foundation_model`, `--lr_params_factors
'{"charge_readouts_lr_factor": 0.1}'` ...). Under the hood `--model MACELR` is
aliased to `MACELES`, the only name that passes MACE's model gates, and the
patched `_build_model` builds a MACELR. The per-epoch results gain
`lr_share_inter`, `mean_abs_q` and `max_abs_q`. A restart whose YAML changes
`alpha` or `charge_scale` is refused when the checkpoint is loaded; the
`*_compiled.model` MACE tries to write is skipped (MACELR refuses TorchScript);
`--enable_cueq`/`--enable_oeq` are refused. See `examples/01-bulk/`.

## Examples

- [`examples/01-bulk`](examples/01-bulk/README.md): 20 frames of RPBE-D3
  water, the deepmd-lr `long_range.yaml`, `train.sh`, and the evaluation /
  diagnose / headroom commands. A smoke example (a minute on the GB10), not a
  benchmark.
- *(Phase 6: `02-molecules`, `03-slab`, `04-multi-head`, `05-finetune-foundation`.)*

## Does it apply to your data?

```bash
mace_lr_headroom --configs train.xyz --r_max 6.0 --charges "O:-0.8,H:0.4"
```

reports the RMS Coulomb force from all pairs and images **beyond** `r_max`
(the exact Ewald total minus the bare `1/r` sum inside the cutoff — the part
no cutoff-`r_max` network can represent) relative to the label force RMS, for
nominal per-element charges or a trained model's (`--model`). Run it before
spending GPU time: deepmd-lr's synthetic molten salt had 17.7 % beyond 6 Å
(a 0.37 eV/Å floor for the local model); the RPBE water example gives 26 %
for SPC-like charges, i.e. an upper bound — the real water charges are
smaller and better screened.

## Choosing `alpha` and the mesh

See [`docs/conventions.md`](docs/conventions.md#choosing-α-and-the-mesh).
Short form: `erfc(α · r_max) ≲ 1e-3` with MACE's per-layer `r_max`
(6 Å → 0.40, 5 Å → 0.48, 4 Å → 0.60); mesh spacing `≤ min(1.0 Å, 1/(2α))`,
fixed `mesh_dimensions` preferred; spline order 6; validate the mesh with the
explicit k-sum on that very mesh.

A fixed mesh is sized for the training cell. In simulation,
`LongRangeCalculator` grows each axis to `ceil(2αL)` for a larger first cell
and then freezes it (`mesh_follow_cell="once"`, the default; `"always"`
re-derives it every call, `"never"` keeps the trained mesh);
`mace_lr_eval_configs --mesh_follow_cell` does the same per frame.

## `pme`, `ewald` or `reference`

All three evaluate the same reciprocal sum minus the self term and background.
`pme` is O(N log N) and is the training backend; `ewald` (nvalchemiops'
explicit k-sum) is the exact oracle used to check a mesh; `reference` is a
pure-torch explicit k-sum that needs no nvalchemiops — slow, but exactly
consistent between energy and gradient, so it carries the tight
finite-difference tests. For 10×192 atoms at a 10³ mesh the term costs 20 ms
(float64) / 9 ms (float32) per training step with forces on the GB10, 26 ms
with the strain derivative; the explicit sum at the default accuracy is 14 ms
there but scales as O(N·K). See `experiments/phase1/README.md`.

## Non-periodic systems

Graphs with `pbc = FFF` get the infinite-volume limit of the same split,
`½ Σ_{i≠j} q_i q_j erf(α r_ij)/r_ij` (no self term, no background, no
cutoff), dispatched per graph from `data["pbc"]`, so periodic and isolated
frames share one batch and one backbone. It is the *same quantity*: putting an
8-charge cluster in a cube of side L, the periodic `recip − self − background`
converges onto it as 1/L³ (−2.4e-3 eV at 80 Å, −3.0e-4 eV at 160 Å, ratio
8.0). The dense O(N²) kernel refuses more than `max_isolated_atoms` (5000)
isolated atoms per batch. *(Dataset example: Phase 6.)*

## Slabs

`pbc = TTF` with `slab_correction: true` adds the Yeh–Berkowitz term
(Ballenegger form for charged slabs) to that graph; a 2D-periodic graph with
the correction off is refused. `slab_open_axis_length` fixes the open-axis
cell length (MACE inflates that row for its neighbour list); the slab is
unwrapped around its vacuum gap and refused if it fills more than half of the
axis, because the correction uses raw normal coordinates. With the correction
a polar 14 Å slab's energy is independent of the open-axis length to 2e-5 eV
over 40–160 Å; without it, it drifts by 10 %. The residual scales as
`exp(−2π L_vac/L_∥)`, so keep `L_vac ≥ 1.5 L_∥` (a warning is issued below).
*(Dataset example: Phase 6.)*

## Several levels of theory (multi-head training)

*(Phase 3/6.)* One latent charge set per head, α shared; `heads_enabled`
masks the long-range term for heads whose data must not carry it
(`pt_head` replay data by default).

`charge_head_map: {mace: dft}` makes a head compute its charges with another
head's charge model (deepmd-lr's `charge_same_as`): two label sources share
one charge model while keeping their own energy readouts, E0 and scale.
`remove_pt_head` / `mace_select_head` keep the owner's charges when reducing
to the mapped head.

## The training schedule

*(Phase 4/5.)* Plan A: joint from scratch, `charge_scale: 0.1`. Plan B:
graft onto a trained short-range MACE or a foundation model with a fresh
charge head, `charge_scale: 0.01`.

### Charge filter and neutrality penalty (deepmd-lr parity)

A material whose atoms each carry a little charge (bulk SiC) can be made to
carry **exactly none** with a trained filter in the `long_range` block,

```yaml
charge_filter: [0.0035, 0.0015]   # c_t, delta (e): |q| < 0.002 -> exactly 0
```

applied in training and in every simulation (override with
`LongRangeCalculator(charge_filter=False)` or `mace_lr_eval_configs
--charge_filter off`). The neutrality penalty `--charge_shift_weight W`
(`--swa_charge_shift_weight` for stage two, `--charge_shift_loss mse|mae`)
keeps the raw charges near the total by themselves, so materials meeting at
an interface do not inherit different raw offsets. Both are off by default;
see [`docs/conventions.md`](docs/conventions.md).

## What to watch

During training, the per-epoch results file (`results/<name>_train.txt`,
JSON lines) carries `lr_share_inter = |Σ E_lr| / |Σ inter_e|`, `mean_abs_q`,
`max_abs_q`, `frac_q_zero` and `rmse_qn` next to MACE's errors. Charges that grow without bound, or a
share that jumps at the SWA switch, are the two failure modes deepmd-lr
documented. With a charge filter, `frac_q_zero` is the fraction of atoms
switched off; with `--charge_shift_weight`, `rmse_qn` is the rms projection
shift the penalty drives down. After training:

```bash
mace_lr_diagnose --model water.model --configs valid.xyz --device cuda --check-mesh
```

prints both long-range shares, the latent charges per element (mean, std) and
which sign branch the head landed on (the global sign is unobservable; the
report flips it so the most electronegative element is negative), the alpha
safety margin `erfc(α r_max)`, the time per frame, and the PME error against
the explicit Ewald sum **on the model's actual mesh** (exit status 1 above
1e-4 relative — the only valid mesh check, the error is not monotonic in the
mesh size).

## Validating a trained model

```bash
mace_lr_eval_configs --model water.model --configs test.xyz --output eval.xyz \
  --device cuda --return_node_energies --long_range '{"method": "ewald", "accuracy": 1e-8}'
```

writes `MACE_energy`, `MACE_forces`, `MACE_charges`, `MACE_energy_long_range`,
`MACE_energy_short_range` (and `MACE_node_energies`, long-range part included)
and reads each frame's `total_charge`. The stock `mace_eval_configs` also runs
on a MACELR file, but evaluates every frame at total charge 0 (it builds its
configurations with an empty key specification). The like-for-like SR/LR twin
protocol is PLAN.md Phase 5.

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

```python
from mace_lr.ase import LongRangeCalculator
atoms.info["charge"] = 0.0                                  # or "total_charge"
atoms.calc = LongRangeCalculator(model_paths="water.model", device="cuda",
                                 long_range={"method": "pme", "mesh_dimensions": [10, 10, 10]})
atoms.get_potential_energy(); atoms.get_forces(); atoms.get_stress()
atoms.calc.results["charges"], atoms.calc.results["energy_long_range"]
```

`LongRangeCalculator` is MACE's ASE calculator plus `charges`, `charges_raw`,
`energy_short_range`, `energy_long_range` and `node_lr_energy` in `results`
(`energies` include the long-range part). `long_range={...}` swaps the
runtime reciprocal settings (method, mesh, `slab_correction`,
`slab_open_axis_length`) — `alpha` and `charge_scale` are refused. Stress is
reported only for fully periodic atoms; a 2D-periodic system needs
`slab_correction: true`; `compile_mode` is refused. A plain `ScaleShiftMACE`
(the short-range twin) is accepted. Check energy conservation before trusting
a trajectory: with the same library deepmd-lr measured NVE drifts of +10.7 /
−0.40 / −0.005 meV/atom/ps at 1.0 / 0.5 / 0.25 fs; a small floor that does not
shrink with the timestep is the PME energy/gradient culling
(`docs/conventions.md`). LAMMPS is **not supported**: the warp custom ops
cannot be TorchScripted and the ML-IAP path passes no cell. No
short-range-only export is shipped either — the short-range net has learned
the `erfc(αr)/r` complement, so a model with the long-range term stripped is
silently wrong physics.

## Convention

The long-range term is the reciprocal-space Ewald sum **minus** the Gaussian
self term (and the neutralising background), in eV; the short-range network
represents the screened real-space part. The bare k-sum counts each
Gaussian's interaction with itself — a smearing artefact, positive-definite in
`q²`, that biases charges toward zero if left in. deepmd-lr adopted this
convention on 2026-09-07; mace-lr uses it from the start.

## GPU molecular dynamics

`mace_lr.nvalchemi` is deepmd-lr's MD engine, ported: a GPU-direct neighbour
list, ASE-style integrators (NVE, Langevin, Nosé–Hoover, MTK NPT/NPH), FIRE
relaxation, Born charges and fields, spatial partitioning across GPUs.

```python
from ase import units
from mace_lr.nvalchemi import Langevin, build_evaluator, read_structure

atoms = read_structure("water.xyz")
ev = build_evaluator("water.model", atoms, devices=["cuda"])
Langevin(ev, atoms, timestep=0.5 * units.fs, temperature_K=300, friction=0.01).run(10_000)
```

Partitioning (two or more devices), Born charges and fields need a model with
one interaction layer (`--num_interactions 1`); one device runs any depth. See
[`docs/engine.md`](docs/engine.md).

## Tests

```bash
pytest -q                 # everything, cpu + cuda when available
pytest -q --device cpu    # CPU only (what CI runs)
pytest -q --runslow       # include the slow physics gates
```

Test files follow deepmd-lr's: `test_env` (Phase 0); `test_pme_physics`
(the nvalchemiops engine itself, with its 0.4.1 quirks pinned),
`test_lr_term` (our term against three independent oracles, gradients,
stress, batching, slabs, timing), `test_isolated_term`, `test_argcheck`
(Phase 1); `test_charge_head`, `test_joint_model` (decomposition, FD forces
and stress with the long-range virial, invariances, double backward to the
charge head, heads, serialisation), `test_pbc_dispatch` (one batch mixing a
molecule, a bulk cell, a slab and a disabled head), `test_plugin_registration`,
`test_state_dict_keys` (Phase 2); `test_ase_calculator`, `test_cli_tools`,
`test_training_smoke` (the real CLI in subprocesses: restart, changed-alpha
refusal, EMA/SWA, two heads, float32, CPU), `test_md_conservation` (NVE drift
vs timestep, `--runslow`) (Phase 3); `test_one_layer` (one interaction layer:
the vendored one-layer config, `remove_pt_head`, the `use_last_readout_only`
refusals; roadmap Phase A), and so on per PLAN.md. Two tests are expected failures pinning nvalchemiops 0.4.1 defects
(Ewald double backward with a per-atom cotangent); they turn into failures the
day upstream fixes them, which is the point.

## Results

*(Phase 5: `experiments/water_twin/RESULTS.md`, `experiments/saltmelt/`.)*

## Status

| Phase | | |
|---|---|---|
| 0 | Environment + PME validation, repo bootstrap | **done** (2026-09-18) |
| 1 | Oracles and the long-range term (`LongRangeEnergy`, reciprocal-only, eV) | **done** (2026-09-18) |
| 2 | Charge head, `MACELR`, registration | **done** (2026-09-18) |
| 3 | CLI, ASE calculator, training smoke | **done** (2026-09-18) |
| 4 | Known-limit trainings (synthetic molten salt, α sweep) | |
| 5 | Water benchmark (like-for-like MACE twin; indicative deepmd-lr table) | |
| 6 | Molecules, slabs, foundation fine-tuning, graft | |
| 7 | Hardening and optimisation | |
| 8 | Born charges, external field, charge losses (v2) | |

Phases 4–8 are reordered by the October 2026 roadmap
([`docs/roadmap-2026-10.md`](docs/roadmap-2026-10.md); executable plan with
gates and budgets in [`docs/roadmap-plan-2026-10.md`](docs/roadmap-plan-2026-10.md)):

| Roadmap phase | | |
|---|---|---|
| A | Strictly local MACE benchmark (water 589/65, 1 vs 2 layers, MACELR twins, compression scans) | **in progress** (2026-10-08, branch `phase-a-benchmark`) |
| B | Parity features: charge filter, neutrality loss, `charge_head_map`, mesh-follows-cell, SiC recipe | **in progress** (branch `phase-b-parity`): filter, neutrality loss, head map, mesh-follows-cell |
| C / C′ | MD engine port (`mace_lr.nvalchemi`) / cuEquivariance | C: **done** (2026-10-08, branch `phase-c-engine`; uncontended timings after the Phase A queue). C′: open |
| D | symmetrix-xl spike (x86 only; short-range / fixed-charge models) | |
| E | Production reruns: water IR first, then PMN FIRE-swap and SiC NEMD | |
| F | PLAN phases 6 and 8 remainder | |

## Licence

LGPL-3.0-or-later (`LICENSE`), the same as deepmd-lr, so code moves between
the two packages without relicensing. MACE itself is MIT.

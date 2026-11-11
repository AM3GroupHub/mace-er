# mace-lr

Long-range electrostatics for **MACE**. Each atom carries a latent charge
predicted from MACE's own node features; the charges are projected exactly
onto the system's total charge and enter a reciprocal-space Ewald/PME term
computed with NVIDIA's `nvalchemi-toolkit-ops` (import name `nvalchemiops`).
The short-range network and the charges are trained jointly, on energies,
forces and stress only — no charge labels.

It is the MACE counterpart of [deepmd-lr](https://github.com/AM3GroupHub/deepmd-lr):
the same energy split, the same `long_range` configuration block, the same
conventions. It is a **plugin, not a fork**: it runs on a stock
`mace-torch==0.3.15` and patches nothing on disk.

What you get:

- **`MACELR`**, a `ScaleShiftMACE` with a charge head and the long-range term
  — forces, virials and stress include the electrostatics;
- **`LocalResidualInteractionBlock`** (`--interaction`), an interaction block
  for layers 2+ that keeps the receptive field at one `r_max` at any depth
  (Allegro / Vivace style locality in MACE's own blocks);
- **`mace_lr_run_train`**, MACE's training CLI that also knows
  `--model MACELR` (every MACE flag still works: multi-head, fine-tuning,
  EMA/SWA, restarts);
- bulk cells, **slabs** (Yeh–Berkowitz) and **molecules** in one batch,
  charged systems, several heads (levels of theory);
- optional **latent dipoles, induced charges and induced dipoles** with a
  learned polarizability (Kim … Cheng, arXiv:2605.05746): the system's
  polarizability for Raman spectra and the dipole part of the Born charges
  ([docs/multipoles.md](docs/multipoles.md));
- an ASE calculator, evaluation and diagnostic tools;
- NVIDIA cuEquivariance kernels, used by default on a GPU when they are
  installed (`enable_cueq=False` turns them off; training opts in with
  `--enable_cueq True`), about 2× faster MD from a thousand atoms;
- **`mace_lr.nvalchemi`**, a GPU molecular-dynamics engine for bulk cells,
  slabs and clusters (NVE, Langevin, Nosé–Hoover, NPT, FIRE and L-BFGS
  relaxation of atoms and cell, Born charges and fields, multi-GPU
  partitioning for models with a receptive field of one `r_max`: one layer,
  or `--interaction LocalResidualInteractionBlock`).

## Install

In an environment that already has `mace-torch==0.3.15` and a CUDA `torch`:

```bash
pip install "nvalchemi-toolkit-ops==0.5.0" "warp-lang==1.17.0"
pip install -e . --no-deps
python scripts/env_smoke.py --device cuda
```

The test packages, the optional cuEquivariance kernels and the reasons for
each pin: [docs/installation.md](docs/installation.md).

## Quick start

**1. Describe the long-range term** in a YAML file (deepmd-lr's block, unchanged):

```yaml
# long_range.yaml
charge_net: {type: copy_readouts, charge_scale: 0.1}
reciprocal: {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
```

**2. Train** with MACE's usual flags plus `--model MACELR --lr_arguments`:

```bash
mace_lr_run_train --name water --model MACELR --lr_arguments long_range.yaml \
  --train_file train.xyz --valid_file valid.xyz --E0s average \
  --r_max 6.0 --num_interactions 1 --num_channels 64 --max_L 1 \
  --pair_repulsion --distance_transform Agnesi \
  --loss weighted --energy_weight 1 --forces_weight 100 \
  --batch_size 4 --lr 0.01 --ema --default_dtype float64 --device cuda
```

Or keep the whole run in one YAML file, the block nested under
`lr_arguments`, and run `mace_lr_run_train --config water.yaml`
([docs/training.md](docs/training.md#one-file-per-run)).

**3. Use the model** — in ASE, or in the GPU MD engine:

```python
from ase import units
from mace_lr.ase import LongRangeCalculator
from mace_lr.nvalchemi import Langevin, build_evaluator, read_structure

atoms = read_structure("water.xyz")
atoms.calc = LongRangeCalculator(model_paths="water.model", device="cuda")
print(atoms.get_potential_energy(), atoms.calc.results["charges"])

ev = build_evaluator("water.model", atoms)              # GPU MD, no ASE in the loop
Langevin(ev, atoms, 0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs).run(10_000)
```

A complete small example (20 water frames, about a minute on one GPU) is in
[examples/01-bulk](examples/01-bulk/README.md); the three-stage SR → LR → FT
curriculum that trains the charge head from energies and forces alone is
[examples/02-sr-lr-ft](examples/02-sr-lr-ft/README.md).

## Documentation

| | |
|---|---|
| [Installation](docs/installation.md) | environment, pins, smoke test |
| [Training](docs/training.md) | the `long_range` block, CLI flags, charge heads, multi-head, fine-tuning, charge filter, neutrality penalty, what to watch |
| [Systems](docs/systems.md) | bulk cells, slabs, molecules and charged systems |
| [Evaluation and diagnostics](docs/evaluation.md) | the ASE calculator (its graph on the GPU, the stress on request), `mace_lr_eval_configs`, `mace_lr_diagnose` |
| [Latent dipoles and induced terms](docs/multipoles.md) | the paper's `-u`, `-iq`, `-iu` terms: configuration, outputs, polarizability, Born charges, fitting ε∞, limits |
| [Molecular dynamics](docs/md.md) | the GPU engine: integrators, relaxation, multi-GPU, Born charges and fields, checkpoints |
| [Conventions](docs/conventions.md) | the energy split, units, the Coulomb constant, choosing α and the mesh, stress sign, numerical caveats |
| [Troubleshooting](docs/troubleshooting.md) | errors and refusals you may meet, and why |
| [Development](docs/development.md) | tests, package layout, how the plugin hooks into MACE |
| [Upstream map](docs/upstream.md) | every hook into mace-torch 0.3.15 and the upstream defects found on the way |

## Licence

LGPL-3.0-or-later (`LICENSE`), the same as deepmd-lr. MACE itself is MIT.

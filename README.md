# MACE-ER

**MACE** with **E**lectrical **R**esponse and **E**xtended **R**ange: the
"ER" stands for both. The model carries charges that respond to their
environment (electrical response), and their electrostatics reach beyond the
cutoff of the short-range network (extended range).

Long-range electrostatics for MACE. Each atom carries a latent charge
predicted from MACE's own node features; the charges are projected exactly
onto the system's total charge and enter a reciprocal-space Ewald/PME term
computed with NVIDIA's `nvalchemi-toolkit-ops` (import name `nvalchemiops`).
The short-range network and the charges are trained jointly, on energies,
forces and stress only — no charge labels.

**Latent multipoles.** Optional latent dipoles (`-u`), quadrupoles
(`-Q`), induced charges (`-iq`) and induced dipoles (`-iu`) of Kim … Cheng
(arXiv:2605.05746) extend the latent charges, for IR and Raman spectra and
Born charges; see
[Dipoles, induced charges and induced dipoles](#dipoles-induced-charges-and-induced-dipoles)
below.

It is a **plugin, not a fork**: it runs on a stock `mace-torch==0.3.15` and
patches nothing on disk.

What you get:

- **`MACEER`**, a `ScaleShiftMACE` with a charge head and the long-range term
  — forces, virials and stress include the electrostatics;
- **`LocalResidualInteractionBlock`** (`--interaction`), an interaction block
  for layers 2+ that keeps the receptive field at one `r_max` at any depth
  (Allegro / Vivace style locality in MACE's own blocks);
- **`mace_er_run_train`**, MACE's training CLI that also knows
  `--model MACEER` (every MACE flag still works: multi-head, fine-tuning,
  EMA/SWA, restarts);
- bulk cells, **slabs** (Yeh–Berkowitz) and **molecules** in one batch,
  charged systems, several heads (levels of theory);
- optional **latent dipoles, quadrupoles, induced charges and induced
  dipoles** with a learned polarizability (Kim … Cheng, arXiv:2605.05746): the system's
  polarizability for Raman spectra and the dipole part of the Born charges
  ([docs/multipoles.md](https://github.com/AM3GroupHub/mace-er/blob/main/docs/multipoles.md));
- an ASE calculator, evaluation and diagnostic tools;
- NVIDIA cuEquivariance kernels, used by default on a GPU when they are
  installed (`enable_cueq=False` turns them off; training opts in with
  `--enable_cueq True`), about 2× faster MD from a thousand atoms;
- **`mace_er.nvalchemi`**, a GPU molecular-dynamics engine for bulk cells,
  slabs and clusters (NVE, Langevin, Nosé–Hoover, NPT, FIRE and L-BFGS
  relaxation of atoms and cell, Born charges and fields, multi-GPU
  partitioning for models with a receptive field of one `r_max`: one layer,
  or `--interaction LocalResidualInteractionBlock`).

## Install

```bash
pip install mace-er
mace_er_env_smoke --device cuda   # optional: checks the environment
```

pip brings `mace-torch==0.3.15`, `nvalchemi-toolkit-ops` and `warp-lang`, and
a `torch` wheel from PyPI if the environment has none. An installed
`torch` ≥ 2.8 is kept, so install a particular CUDA build of `torch` first if
you need one. `pip install "mace-er[cueq]"` adds NVIDIA's cuEquivariance
kernels (CUDA 13; `mace-er[cueq-cu12]` for CUDA 12).

A development install, the test packages and the reasons for each pin:
[docs/installation.md](https://github.com/AM3GroupHub/mace-er/blob/main/docs/installation.md).

## Quick start

**1. Describe the long-range term** in a YAML file:

```yaml
# long_range.yaml
charge_net: {type: copy_readouts, charge_scale: 0.1}
reciprocal: {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
```

**2. Train** with MACE's usual flags plus `--model MACEER --lr_arguments`:

```bash
mace_er_run_train --name water --model MACEER --lr_arguments long_range.yaml \
  --train_file train.xyz --valid_file valid.xyz --E0s average \
  --r_max 6.0 --num_interactions 1 --num_channels 64 --max_L 1 \
  --pair_repulsion --distance_transform Agnesi \
  --loss weighted --energy_weight 1 --forces_weight 100 \
  --batch_size 4 --lr 0.01 --ema --default_dtype float64 --device cuda
```

Or keep the whole run in one YAML file, the block nested under
`lr_arguments`, and run `mace_er_run_train --config water.yaml`
([docs/training.md](https://github.com/AM3GroupHub/mace-er/blob/main/docs/training.md#one-file-per-run)).

**3. Use the model** — in ASE, or in the GPU MD engine:

```python
from ase import units
from mace_er.ase import LongRangeCalculator
from mace_er.nvalchemi import Langevin, build_evaluator, read_structure

atoms = read_structure("water.xyz")
atoms.calc = LongRangeCalculator(model_paths="water.model", device="cuda")
print(atoms.get_potential_energy(), atoms.calc.results["charges"])

ev = build_evaluator("water.model", atoms)              # GPU MD, no ASE in the loop
Langevin(ev, atoms, 0.5 * units.fs, temperature_K=300, friction=0.01 / units.fs).run(10_000)
```

A complete small example (20 water frames, about a minute on one GPU) is in
[examples/01-bulk](https://github.com/AM3GroupHub/mace-er/blob/main/examples/01-bulk/README.md); the three-stage SR → LR → FT
curriculum that trains the charge head from energies and forces alone is
[examples/02-sr-lr-ft](https://github.com/AM3GroupHub/mace-er/blob/main/examples/02-sr-lr-ft/README.md); dipoles, induced dipoles and
the IR and Raman spectra of water are
[examples/03-water-multipoles](https://github.com/AM3GroupHub/mace-er/blob/main/examples/03-water-multipoles/README.md).

## Dipoles, induced charges and induced dipoles

Four optional terms ride on the latent charges, learned like them from
energies and forces alone: a dipole `u_i` per atom read from the l = 1
features (`-u`), a traceless quadrupole `Q_i` per atom (`-Q`), induced
charges `Δq_i = −κ_i (Φ_i − μ)` that respond to the electrostatic potential
(`-iq`), and induced dipoles `Δu_i = α_i E_i` with a learned isotropic or
anisotropic polarizability (`-iu`). A model with `α`
gives the system's electronic polarizability frame by frame, hence Raman
spectra; dipoles and induced terms add their parts to the Born charges, hence
IR spectra. On the paper's water set (RPBE-D3), the test force error falls
from 17.4 meV/Å with charges only to 10.7 with `-u` and 9.3 with an
anisotropic `-uiu`.

**1. Switch the terms on** in the `long_range` block; an empty mapping `{}`
takes the defaults. Use `method: pme`, `max_L ≥ 1` for dipoles and
`max_L ≥ 2` for an anisotropic `α`:

```yaml
lr_arguments:
  charge_net: {type: copy_readouts, charge_scale: 0.1}
  reciprocal: {alpha: 0.71, method: pme, mesh_dimensions: [24, 24, 24], spline_order: 6}
  dipole_net: {dipole_scale: 0.1}                         # -u
  induced_dipole: {alpha_scale: 0.01, anisotropic: true}  # -iu
  # induced_charge: {}                                    # -iq
  # quadrupole_net: {quadrupole_scale: 0.1}               # -Q: mesh h <= 1/(3.8 alpha)
```

Train as above (`mace_er_run_train --config water-uiu.yaml`). With one
interaction layer the charge part of the Born charges and of the IR current
takes one backward pass; deeper models take one per atom.

**2. Evaluate** with the ASE calculator, which also returns `dipoles`,
`atomic_polarizability`, `induced_charges`, `induced_dipoles` and
`polarization`; with `eps_inf` a model with `α` adds the system
`polarizability` (3 × 3, Å³):

```python
import ase.io
from mace_er.ase import LongRangeCalculator
from mace_er.model.born import born_charges_multipole

atoms = ase.io.read("water.xyz")
atoms.calc = LongRangeCalculator(model_paths="water-uiu.model", device="cuda", eps_inf=1.78)
atoms.get_forces()
alpha = atoms.calc.results["polarizability"]
z = born_charges_multipole(atoms.calc.models[0], atoms)["Z"]  # (N, 3, 3), latent
```

On a GPU the calculator runs these models with cuEquivariance when it is
installed (`enable_cueq=False` keeps e3nn).

**3. Spectra and ε∞.** `scripts/dipole_water_md.py` runs NVT through the
calculator and records the current and `Σ α_i` at every step;
`scripts/dipole_water_spectra.py` turns them into IR and reduced Raman
spectra. `scripts/dipole_water_eval.py` and `scripts/dipole_born_eps.py` fit
ε∞ to DFT Born charges. [examples/03-water-multipoles](https://github.com/AM3GroupHub/mace-er/blob/main/examples/03-water-multipoles/README.md)
runs all of it on water, with a smoke run and our results: test errors by
level, Born charges and the IR and Raman spectra against experiment.

**MD.** The GPU MD engine (`mace_er.nvalchemi`) runs these models too, with
their Born charges, on one GPU or several ([docs/md.md](https://github.com/AM3GroupHub/mace-er/blob/main/docs/md.md)).

**Limits.** `method: ewald` is refused, and the IR current of
`scripts/dipole_water_md.py` needs a one-layer model without induced
charges. Details, outputs
and units: [docs/multipoles.md](https://github.com/AM3GroupHub/mace-er/blob/main/docs/multipoles.md).

## Documentation

| | |
|---|---|
| [Installation](https://github.com/AM3GroupHub/mace-er/blob/main/docs/installation.md) | environment, pins, smoke test |
| [Training](https://github.com/AM3GroupHub/mace-er/blob/main/docs/training.md) | the `long_range` block, CLI flags, charge heads, multi-head, fine-tuning, charge filter, neutrality penalty, what to watch |
| [Systems](https://github.com/AM3GroupHub/mace-er/blob/main/docs/systems.md) | bulk cells, slabs, molecules and charged systems |
| [Evaluation and diagnostics](https://github.com/AM3GroupHub/mace-er/blob/main/docs/evaluation.md) | the ASE calculator (its graph on the GPU, the stress on request), `mace_er_eval_configs`, `mace_er_diagnose` |
| [Latent dipoles and induced terms](https://github.com/AM3GroupHub/mace-er/blob/main/docs/multipoles.md) | the paper's `-u`, `-Q`, `-iq`, `-iu` terms: configuration, outputs, polarizability, Born charges, fitting ε∞, limits |
| [Molecular dynamics](https://github.com/AM3GroupHub/mace-er/blob/main/docs/md.md) | the GPU engine: integrators, relaxation, multi-GPU, Born charges and fields, checkpoints |
| [Conventions](https://github.com/AM3GroupHub/mace-er/blob/main/docs/conventions.md) | the energy split, units, the Coulomb constant, choosing α and the mesh, stress sign, numerical caveats |
| [Troubleshooting](https://github.com/AM3GroupHub/mace-er/blob/main/docs/troubleshooting.md) | errors and refusals you may meet, and why |
| [Development](https://github.com/AM3GroupHub/mace-er/blob/main/docs/development.md) | tests, package layout, how the plugin hooks into MACE |
| [Upstream map](https://github.com/AM3GroupHub/mace-er/blob/main/docs/upstream.md) | every hook into mace-torch 0.3.15 and the upstream defects found on the way |

## Licence

LGPL-3.0-or-later (`COPYING.LESSER`, with the GPL-3.0 text it builds on in
`COPYING`). MACE itself is MIT.

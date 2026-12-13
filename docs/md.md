# Molecular dynamics on the GPU (`mace_er.nvalchemi`)

A GPU MD engine for MACE and MACEER models: a GPU
neighbour list, ASE-style integrators, FIRE, FIRE2 and L-BFGS relaxation,
Born charges and fields, and spatial partitioning across GPUs, for bulk
cells, slabs and clusters. Positions, velocities and forces stay on the
device; a step reads back a few bytes.

```python
from ase import units
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace_er.nvalchemi import FIRE2, Langevin, build_evaluator, read_structure

atoms = read_structure("water.xyz")  # bulk cell, slab or cluster; a slab gets vacuum
ev = build_evaluator("water.model", atoms)  # one GPU; devices=[...] for several

FIRE2(ev, atoms).run(fmax=0.05, steps=2000)  # relax first
MaxwellBoltzmannDistribution(atoms, temperature_K=300)
Stationary(atoms)
md = Langevin(
    ev,
    atoms,
    0.5 * units.fs,
    temperature_K=300,
    friction=0.01 / units.fs,
    logfile="md.log",
    loginterval=100,
    trajectory="md.extxyz",
    traj_interval=400,
)
md.run(100_000)
```

Units are ASE's throughout: `timestep` in ASE time (`0.5 * units.fs`),
`friction` in 1/ASE time, `tdamp`/`pdamp` in ASE time, `pressure_au` in eV/Å³.

## The evaluator

`build_evaluator(model, atoms, devices=None, head=None, long_range=None, **kw)`
loads a `.model` file (or takes a model) and returns a
`DistributedEvaluator`, shared by every MD and relaxation object you build on
it. Useful keywords:

| keyword | meaning |
|---|---|
| `devices` | `["cuda"]` (default) or one entry per partition, e.g. `["cuda:0", "cuda:1"]` |
| `compute_virial` | needed for NPT and cell relaxation |
| `total_charge` | the system's charge (default: `atoms.info["charge"]` or `["total_charge"]`, else 0) |
| `head` | which head of a multi-head model |
| `long_range` | reciprocal settings for this run (method, mesh …; not `alpha`) |
| `charge_filter` | `False` switches a trained filter off |
| `compute_born`, `efield`, `eps_inf` | Born charges and an external field (below) |
| `edge_padding` | `"compact"` (default) or `"masked"`: one host read per step fewer, slightly more memory |
| `response_mode` | `"retain"` (default) or `"recompute"`: one more forward per step, much less memory |
| `enable_cueq` | `None` (default): cuEquivariance kernels on a CUDA device when they are installed, e3nn otherwise; `True`/`False` force it ([below](#cuequivariance)) |
| `charge_sign` | `"auto"` (default) reports charges and Born tensors on the chemically conventional sign branch; `+1`/`-1` fix it ([below](#born-charges-and-an-external-field)) |
| `skin`, `repartition_every`, `memory_headroom` | halo control for several partitions (defaults are measured, see below) |

The selected head respects the model's `heads_enabled` settings; a disabled
head (including `pt_head` by default) runs with short-range energy and forces
only. Conflicting `charge` and `total_charge` entries in `atoms.info` are
refused unless `total_charge=` explicitly selects the value for this run.

`ev(positions)` returns `(energy, forces)`; `ev.results` holds `charge`,
`energy_long_range`, `energy_short_range`, `atom_energy`, … and, with
`compute_virial`, `ev.virial` / `ev.stress`.

The structure's `pbc` picks the 3D, the slab or the isolated sum
([below](#clusters-and-molecules)). For the periodic sums the PME mesh is set
from the structure's cell, never coarser than `1/(2α)` (`1/(2.7α)` with
dipoles or induced terms, `1/(3.8α)` with quadrupoles), and kept for the run.

## Integrators

| class | ensemble | extra arguments |
|---|---|---|
| `VelocityVerlet` | NVE | |
| `VelocityRescaling` | NVT (rescaling) | `temperature_K`, `interval`, `tolerance` |
| `Langevin` | NVT (BAOAB) | `temperature_K`, `friction`, `fixcm`, `seed` |
| `NoseHooverChainNVT` | NVT | `temperature_K`, `tdamp`, `tchain`, `tloop` |
| `MTKNPT` | NPT (Martyna–Tobias–Klein) | `temperature_K`, `pressure_au`, `tdamp`, `pdamp`, `cell="full"\|"orthorhombic"\|"isotropic"` |
| `MTKNPH` | NPH | `pressure_au`, `pdamp`, `cell` |

All take `(evaluator, atoms, timestep, ...)` and the common options
`logfile`, `loginterval`, `extra_columns`, `trajectory`, `traj_interval`,
`trajectory_properties`, `checkpoint`, `checkpoint_interval` and
`max_temperature` (stops a run that heats past it with
`MDInstabilityError`) and `user_metadata` (a JSON dict of your own that
travels with the checkpoints). They provide `run(steps)`, `irun(steps)`,
`attach(callback, interval)` for observers, and `stop()` (end the run at the
end of the current step, writing the checkpoint: an observer that watches
the wall clock is how a cluster job segments a long run).

- `atoms` is kept in sync with the device at log, trajectory and observer
  intervals and at the end of a run. Positions are **unwrapped** (never
  folded into the cell).
- ASE's `FixAtoms` on `atoms` holds those atoms in place (the barostats refuse
  them).
- Several objects may use one evaluator one after another (relax → NVT → NPT)
  without copying the model.

### Checkpoints

```python
md = Langevin(
    ev,
    atoms,
    dt,
    temperature_K=300,
    friction=0.01 / units.fs,
    checkpoint="run.ckpt.npz",
    checkpoint_interval=10_000,
)
...
md = Langevin.from_checkpoint(ev, atoms, "run.ckpt.npz")  # continues exactly
```

Restart trims the original log and extxyz trajectory to their checkpoint
offsets. A different file selected with `logfile=` or `trajectory=` is
appended to without trimming its existing contents.

A checkpoint stores positions, velocities, the cell and the thermostat or
barostat state, and refuses to restore onto a different system or physics
(atoms, masses, cutoff, total charge, head, field, `eps_inf`, a fixed
`charge_sign`, boundary, virial). The log and trajectory are trimmed back
to it after a hard kill.

It also carries `md.user_metadata`, a JSON-serialisable dict the driver
script owns (stage, field, seed ...), restored with the run or replaced by
passing `user_metadata=` to `from_checkpoint`.
`MolecularDynamics.peek_checkpoint(path)` reads the class, step count, time
and that dict without building an evaluator, for a script deciding what to
run next.

## Relaxation

`FIRE(ev, atoms, ...)` (ASE's defaults), `FIRE2(ev, atoms, ...)` (FIRE 2.0)
and `LBFGS(ev, atoms, memory=6, maxstep=0.2)` (limited-memory BFGS under a
trust region, no line search) with `run(fmax=..., steps=...)`. On a
192-water frame of the Phase A model L-BFGS reached 0.05 eV/Å in 94 steps
from an MD snapshot against 170 for FIRE and 281 for FIRE2, and in 90–122
steps with the cell from a 4 % stretch against 198–321 and 261–350. `relax_cell=None | "isotropic" |
"orthorhombic" | "full"` relaxes the cell too towards `pressure_au` (needs
`compute_virial=True`; `run(smax=...)` sets the stress tolerance). The cell
moves on nvalchemiops' own variable-cell kernels with six parameters, so it
cannot rotate: a cell that is not in the triangular form a kernel needs is
rotated into it for the run and everything comes back in the start's
orientation (first lattice vector's direction and second's plane kept), log
rows and trajectory frames included; a diagonal cell is never rotated. A run
that does not converge, raises the energy or changes the covalent-bond
topology raises `RelaxationError`, unless `check=False`. Divergence and
non-finite energy, force or virial always stop the run. A failed evaluation,
including one during frame restoration, leaves `atoms` and the evaluator in
the start's orientation with their cached results invalidated.
Relax a packed starting structure before MD: a model has never seen its
clashes.

## Several GPUs

```python
ev = build_evaluator("water.model", atoms, devices=["cuda:0", "cuda:1"])
```

The system is cut into one block per device, each with a halo of ghost atoms
`r_max + skin` wide; short-range work is split, the long-range sum is
gathered onto the first device (it does not survive spatial decomposition),
and the charge-response force goes back to each block. Results are identical
to one device (charges to 1e-10 e, forces to 1e-8 eV/Å).

**This needs a model whose receptive field is one `r_max`**: one interaction
layer (`--num_interactions 1`), or local blocks for layers 2+
(`--interaction LocalResidualInteractionBlock`, see
[training.md](training.md)); the halo covers one cutoff. A model that sees
further (stock blocks at layers 2+) runs on one device (any size the memory
allows) and is refused on several. The skin is chosen
automatically from the cell and the partition count, and capped by a
first-step memory measurement; on an out-of-memory error it is halved and the
step retried.

## Born charges and an external field

```python
ev = build_evaluator("water.model", atoms, efield=[0.0, 0.0, 0.05], eps_inf=3.1)
```

- `compute_born=True` adds `ev.results["born_charge"]`, `(N, 3, 3)`, from
  one extra backward pass. `born_form` sets the form. The default since
  2026-11-24 is `"pair"`, the symmetric pair form (B),
  `Z_i = q_i I + ½ Σ_{dst(e)=i} r_e ⊗ g_e − ½ Σ_{src(e)=i} r_e ⊗ g_e`.
  It keeps the acoustic sum rule `Σ_i Z_i = Q I` exactly.
  `born_form="moment"` gives the local `∂P/∂r` per edge (form (A)),
  `Z_i = q_i I − Σ_{src(e)=i} r_e ⊗ g_e`, which `born_charges_reference`
  also computes ([multipoles.md](multipoles.md#born-charges)). It was the
  engine's form from 2026-11-11 to 2026-11-24 and is kept for tests. In both
  forms a ghost's share goes back to its owner as its force does. The moment
  form leaves the projection's moment out along every axis, periodic and
  open, and so misses `Σ_i Z_i = Q I` by about 1e-3 e per atom.
  `born_sum_rule=True` (default) shifts the mean to restore the rule, so a
  neutral system feels no net field force. For the pair form the shift is
  round-off. `born_sum_rule=False` reports the raw tensors.
- `efield` (V/Å) adds the force `F_i = Z_iᵀ E`; it implies `compute_born`.
  A checkpoint written in a field records `born_form`, so a run in a field
  resumes only in the form it started in.
  The field force is not the gradient of an energy, so `E_tot` is not
  conserved under a field: use a thermostat.
- `eps_inf` scales the reported charges and Born tensors by `√ε∞` (and hence
  the field force); energies are unchanged. The ASE calculator and
  `mace_er_eval_configs` take the same `eps_inf` for their charges
  ([evaluation.md](evaluation.md#the-ase-calculator)).
- **Sign branch.** The energy is bilinear in the charges, so a trained head
  sits on one of two exactly degenerate sign branches; `mace_er_diagnose`
  reports which. On the flipped branch the Born tensors, and with them the
  field force, point the wrong way. The evaluator's `charge_sign="auto"`
  (default) chooses, at the first evaluation and on the device, the sign on
  which the most electronegative element present carries a negative mean
  charge, and applies it to the reported `charge`, `dE_dq` and `born_charge`
  and hence the field force; `charge_sign=±1` fixes it; `ev.charge_sign`
  tells which was used. Energies and field-free forces never change. A
  charged system (`total_charge ≠ 0`) has no such degeneracy, so `"auto"`
  leaves it alone there.
- Born charges and fields need a receptive field of one `r_max` (one layer,
  or local blocks for layers 2+), and are refused together with
  `compute_virial` (field) and a charge filter. A reference for any depth
  and the comparison with DFT: [evaluation.md](evaluation.md#born-charges-against-dft).

## Models with dipoles, quadrupoles and induced terms

A MACEER model with latent dipoles, quadrupoles, induced charges or induced
dipoles ([multipoles.md](multipoles.md)) runs in the engine like any other,
on one GPU or several (one interaction layer for several). `ev.results` then
also holds `dipoles`, `kappa`, `atomic_polarizability`, `potential`,
`field`, `induced_charges` and `induced_dipoles`, and with quadrupoles also
`quadrupoles` and `field_gradient`. These are latent quantities in the
model's units, so `Σ_i (u_i + Δu_i)` and `Σ_i α_i` come every step without a
backward pass. The long-range step checks its inputs on the host at every
call (it wraps the training term), so a step costs a few host reads more
than a charge-only model's. With `compute_born=True` the results add
`born_charge_q`, `born_charge_dq` and `born_charge_u` beside their total
`born_charge`, as `born_charges_multipole` defines them. `born_form` sets the
form of `born_charge_q` only. The two induced parts cost one backward pass
per tensor row (up to nine). `eps_inf` must stay 1: these models turn latent
into physical quantities with `√(ε∞/(1 + χ))` per frame, which the engine
does not apply.

## Slabs

`read_structure` keeps the file's `pbc`; with one open axis it pads the
vacuum to at least 20 Å (`vacuum=`), centres the slab and keeps the cell
right-handed. The evaluator then uses the slab sum. Atoms must stay inside the
cell along the open axis; one that leaves is reported with its index.

## Clusters and molecules

A structure with no periodic axis (`pbc F F F`: a molecule, a cluster, a
droplet) runs on the direct isolated sum
([systems.md](systems.md#molecules-and-clusters)), with no mesh and no
images. It needs no cell: `read_structure` and `build_evaluator` take the
atoms as they are (a zero cell, or whatever dummy cell a file carries, is
never read), and the neighbour list boxes the atoms itself, nvalchemiops'
bounding-box mode: the box is fixed at the first search with a small margin,
and an atom that later leaves it (an evaporating molecule) is clamped into
an edge cell of the cell list, which keeps the search complete; nothing is
reported.

The engine always runs the sum on the chunked kernel
(`SystemIsolatedEnergy`; `isolated_kernel` and `max_isolated_atoms` do not
apply), in the model's dtype. A float32 model pays about 8 ms forward and
37 ms backward per step at 27,000 atoms on a GB10 (0.4 s in float64);
`long_range={"isolated_dtype": "float64"}` asks for the precise sum. One
device only (the sum does not partition), no virial (`compute_virial`, the
barostats and cell relaxation are refused: there is no cell to strain), Born
charges and a field as for a bulk cell. A wire (one periodic axis) is still
refused.

## Cost and memory

e3nn MACE is heavier per atom than compressed descriptor models. Measured on
an NVIDIA GB10 with a one-layer, 64-channel MACEER (energy, forces, charges;
another job sharing the GPU, so upper bounds):

| atoms | float64 | float32 | peak memory (f64) |
|---|---|---|---|
| 192 | 64 ms/step | 33 ms/step | 0.4 GiB |
| 1,536 | 408 ms/step | 164 ms/step | 3.0 GiB |

Levers: cuEquivariance (on by default on a GPU when installed, below), float32
(`default_dtype="float32"` when loading), `response_mode="recompute"`,
`edge_padding="masked"`, more GPUs (models with a receptive field of one
`r_max`).

## cuEquivariance

```python
ev = build_evaluator("water.model", atoms)  # enable_cueq=None: on for a GPU
```

converts the model to NVIDIA's cuEquivariance kernels after loading whenever
it runs on a CUDA device and the optional packages are installed
([installation.md](installation.md)); `enable_cueq=False` keeps e3nn and
`True` refuses to run without the kernels. Results equal the
e3nn model to round-off, with the same per-step host reads. Measured in the
engine on a GB10 (one-layer, 64-channel MACEER, one device; GPU shared with
another job):

| atoms | e3nn f64 | cuEq f64 | e3nn f32 | cuEq f32 | memory f64, e3nn → cuEq |
|---|---|---|---|---|---|
| 192 | 62 ms | 41 ms | 31 ms | 35 ms | 0.39 → 0.30 GiB |
| 1,536 | 415 ms | 221 ms | 116 ms | 72 ms | 3.0 → 2.2 GiB |
| 6,144 | 1,481 ms | 723 ms | 579 ms | 250 ms | 11.9 → 8.9 GiB |

Small systems in float32 are launch-bound and gain nothing (at 192 atoms the
default costs 4 ms per step; `enable_cueq=False` avoids it); from about a
thousand atoms the kernels halve the step. Two-layer models gain more (up to
5.6× for a model evaluation).

**The convolution is fused on every GPU.** MACE's converter fuses the
cuEquivariance convolution only for the device string `"cuda"`. mace-er also
builds the fused convolution for a numbered device such as `"cuda:1"` and for
a model already on a GPU. mace-er 0.1.0 built the unfused convolution in both
cases. The unfused model gives the same results to round-off, but it is
slower and holds per-edge messages. The table gives NVT on one B200 with a
29,160-atom cell in float32, the model loaded on `"cuda:1"`.

| model | ms/step, unfused | ms/step, fused | peak memory, unfused → fused |
|---|---|---|---|
| charges | 65.5 | 41.3 | 25.4 → 10.3 GiB |
| charges and latent dipoles | 145.6 | 102.9 | 25.4 → 10.3 GiB |

`mace_er.cueq.fused_convolutions(model)` counts the fused convolutions of a
model.

## Not provided

LAMMPS (see [installation.md](installation.md)); wires (`pbc` with exactly one
periodic axis); a short-range-only export of a MACEER model (its short-range
part learned only the screened remainder of the Coulomb interaction).

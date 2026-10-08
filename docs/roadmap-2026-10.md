# Roadmap, October 2026: a strictly local MACE as the short-range model

Written 2026-10-08, after the ZBL study in deepmd-lr (`feat/dpa4c-zbl`,
`experiments/zbl/`). It reorders the open phases of [`PLAN.md`](../PLAN.md)
(4–8) around a decision: **the short-range model moves from DPA4C to a
strictly local MACE, and the MD engine of deepmd-lr moves here.** What is
already built (phases 0–3) is kept; what follows is the order in which the
rest should happen and why.

## 1. Why leave DPA4C

The ZBL study set out to give DPA4C a repulsive wall for collisions. It
ended with three findings, each measured on trained models (water `mae32`
589/65, PMN `pmn-lr-joint`, SiC LES v2, all with their ZBL twins):

1. **An additive ZBL prior changes nothing that matters.** With a fixed or a
   covalent-radii cutoff, trained with the term, test accuracy is identical
   to the plain twin (water F 0.0202 → 0.0203–0.0212 eV/Å, PMN 0.0436 →
   0.0443), and compressing one pair in a real frame both models still run
   to −10³…−10⁵ eV below ~0.75 Å: the DPA4C features and, worse, the charge
   head extrapolate there with arbitrary sign, and a few eV of ZBL do not
   register.
2. **A clamp on the descriptor input works mechanically but is only as good
   as its radius.** Freezing the length the descriptor sees gives a flat
   network below the freeze and a monotone ZBL wall on top — *when the
   frozen length is one the network was trained on*. At 0.7 × covalent sum
   (0.1–1.5 Å below the data floors) the frozen value was −160 eV for O–H,
   −10⁸ eV for O–O (the charge head), and PMN's energy error grew 2.6×
   because the remap's transition squeezed the shortest sampled bonds. The
   only radius that can work is the per-pair data floor; untested, and a
   patch on a descriptor that was not designed for it.
3. **The root cause is the radial embedding.** DPA4C's Bessel basis is fed
   the raw distance and has no bounded transform; MACE's embedding computes
   the cutoff envelope from the raw distance and the Bessel basis from a
   bounded, per-pair (covalent-radii) transform, and ships the pair
   repulsion as part of the architecture, trained with. Doing the same for
   DPA4C means a deepmd-kit change to the descriptor, its compression tables
   and the CUDA kernels — not a plugin change.

Add the maintenance cost of the deepmd-kit dependency met along the way (the
graph lower and its export paths, `DP_CUDA_INFER` levels, compression
preconditions, `type_map` conventions, a checkpoint loader that silently
drops an unknown model key) and the case for a model whose short-range
architecture already has what we need is strong.

## 2. The target

Three components, with one honest constraint on how they connect.

### 2.1 Short-range: strictly local MACE (`num_interactions = 1`)

One interaction layer, receptive field = `r_max`: the counterpart of the
one-hop DPA4C that the partitioned MD can domain-decompose with a single
halo. Trained with MACE's own `--pair_repulsion` (ZBL × covalent-radii
envelope, softened screening) and `--distance_transform Agnesi`. What is
given up is MACE's second layer; **Phase A measures that cost before
anything else is built.** If a one-layer model is markedly worse than
`mae32`, the alternative is two layers with a two-hop halo in the
partitioner (possible, not free).

### 2.2 Long-range: this package + nvalchemiops, unchanged in physics

`MACELR` already does what deepmd-lr's `dp_lr` does: a latent-charge head
on the shared node features, exact projection to the total charge, the
reciprocal-space term (`recip − self − background`, PME, Yeh–Berkowitz,
isolated limit), α/mesh rules, and the conventions in
[`conventions.md`](conventions.md). The pieces deepmd-lr grew afterwards and
this package does not have yet: the **trained charge filter**
(`long_range.charge_filter`, deepmd-lr a001798), the **`ener_lr`
neutrality loss**, Born charges / external field / `eps_inf` (PLAN phase 8),
and `charge_same_as` for multi-head sharing.

### 2.3 MD engine: port `deepmd_lr.nvalchemi`

The engine is the most mature thing we own and is model-agnostic in all but
one place. What it needs from a model: a graph forward on (types, edge
index, edge vectors, mask, CSR views) returning per-node energies; the
captured node features for the charge head; and a leaf to differentiate the
charges against for the charge-response force. deepmd-lr gets these by
wrapping the descriptor's `call_graph` (`_capturing_backbone`); for MACE
they are a forward hook on the interaction output and the model's own
`vectors` leaf. Everything else transfers as is: the GPU-direct neighbour
list (nvalchemiops cell list + Warp CSR kernels, one download per step),
partitions kept across cell changes, halo fold at rebuild, the ASE-style
integrators (NVE, Langevin, Nosé–Hoover, MTK NPT/NPH, velocity rescaling),
FIRE/FIRE2 cell relaxation, `FixAtoms`, slabs on the GPU path, the Born CSR
kernel, `Thermo`, and the sync budget pinned by `test_sync.py`.

Reference points to beat or match: deepmd-lr compressed DPA4C-LR at 55 ms/step
for a 33k-atom SiC slab and 97 ms/step for 1.96 M atoms on one H200.

### 2.4 symmetrix-xl: a short-range accelerator, not the engine

[symmetrix-xl](https://github.com/bonan-group/symmetrix-xl) (Witt's
Symmetrix extended by Bonan's group; arXiv:2610.01036) evaluates frozen MACE
checkpoints with streamed-edge execution and model-specialised JIT kernels
on CPU/CUDA/HIP, with an ASE calculator and a LAMMPS pair style, and reports
700 M atoms at 94 % weak-scaling efficiency on 64 A800s. **It has no charges,
no electrostatics, and exposes neither node features nor their gradients.**
So it cannot carry the learned-charge term: the charge-response force needs
`dE_lr/dq · dq/dr` back through the model. Its place is therefore
(a) short-range-only models and (b) systems where fixed or
environment-independent charges suffice (SiC-like, where the LR term is
nearly inactive once the filter is on), run in LAMMPS with PPPM. The decision
is made in Phase D after measuring the PyTorch + cuEquivariance throughput:
if that is within 2–3× of symmetrix-xl at our system sizes, the engine switch
is not worth losing learned charges.

## 3. Phases

Each phase ends with a gate on this machine (GB10) or on VANDA, as the
original plan does. Phases 4–8 of `PLAN.md` are folded in where they belong.

| | Phase | Gate |
|---|---|---|
| **A** | **Strictly local MACE benchmark.** Train MACE (stock `mace_run_train`) on the water 589/65 split: `num_interactions` 1 vs 2, 64 channels, `L_max` 1, r_max 6, `--pair_repulsion`, `--distance_transform Agnesi`; then the same two as `MACELR`. Evaluate on `H2O_BEC.xyz` (held out: 0/100 frames in the training set). | A table against `mae32`/`sr_mae32` (F 0.0155/0.0190 eV/Å MAE, E 0.19/0.17 meV/atom; LR cuts force error 18 %). Decision: one layer, or two layers + two-hop halo. Also the O–H and O–O compression scans from `deepmd-lr/experiments/zbl/tmp_wall/wall_curve.py`: the wall must be monotone with no sign change. |
| **B** | **Parity features.** Trained charge filter, `ener_lr` loss, `charge_same_as`; multi-head on the SiC LES v2 dataset (distill → fine-tune, as `sic_les_v2`). | deepmd-lr's `test_charge_filter`/`test_neutrality_loss` ported; the SiC two-stage recipe trains and its L11/L32 checks (bulk charge exactly zero with the filter) pass. |
| **C** | **Engine port.** `mace_lr.nvalchemi`: driver, evaluator, partition, nlist, MD classes, thermo, Born CSR — from deepmd-lr with the capture replaced by a hook. Serial = partitioned = ASE on one and two partitions; `test_sync` download counts; NVE drift at 0.25/0.5/1.0 fs. | Energies/forces/virial equal to the ASE calculator to float32 noise on 1 and 2 partitions; ms/step for 33k and 169k atoms on the GB10 and 1.96 M on an H200, against the deepmd-lr numbers above. |
| **C'** | **cuEquivariance** inside the engine (`--enable_cueq` is refused today because of the plugin's readouts and TorchScript; lift it). | Same parity gates; speed-up measured. |
| **D** | **symmetrix-xl path** for short-range-only and fixed-charge models: checkpoint → JSON, ASE and LAMMPS (`pair_style symmetrix` + PPPM for fixed charges). | Energies/forces equal to PyTorch to float32 noise; throughput vs Phase C/C'. Decide its role. |
| **E** | **Production rerun.** Water IR (1 ns, four fields), PMN FIRE-swap, SiC NEMD G on the new models. | Each matches or beats the deepmd-lr result it replaces, with the compression scans clean. |
| **F** | PLAN phases 6 and 8 as before (molecules, slabs, foundation fine-tuning, graft; Born charges, field, charge losses). | As in `PLAN.md`. |

Phase A is a week of training time and no code; it is the one that can still
send us back. Nothing in B–D should start before its table exists.

## 4. Lessons carried over (so they are not relearned)

- A repulsive prior is **not** a safety device unless the network is kept on
  trained inputs; with MACE that is the radial transform's job, so Phase A
  must verify the scans, not assume them.
- Data floors are 0.75–0.96 × the covalent-radii sum for bonded pairs and
  unrelated to it for non-bonded ones (O–O in an oxide: 2.4 Å vs 1.32); any
  per-pair radius derived from covalent radii alone is a guess.
- The charge head is the first thing to blow up out of distribution. Watch
  `charges` and `energy_long_range` in every scan, not just the total.
- The halo must be rebuilt from folded coordinates (deepmd-lr `eddd4a3`),
  Nosé–Hoover forces must not be halved (`nhc-halfforce`), and NPT densities
  need the fixed-mesh rule — all three cost us trajectories once.
- Jobs on the clusters import the environment's checkout of the branch and
  log the commit; no per-job copies of the source.
- One model, one twin: every long-range model is trained next to its
  short-range twin with the same seed, and every number is quoted against it.

## 5. Open questions

1. Is one interaction layer acceptable (Phase A decides)? If not, a two-hop
   halo in the partitioner or a message-passing scheme across partitions.
2. Fixed `mesh_dimensions` vs `mesh_spacing` for cells that change (NPT):
   deepmd-lr settled on fixed dimensions; the same rule here.
3. Which of the three production studies is the first to move: water IR is
   the cheapest and has the sharpest reference (IR spectrum, BEC); PMN has
   the cleanest held-out test; SiC exercises multi-head and the filter.
4. Whether to keep deepmd-lr maintained in parallel after Phase E, or freeze
   it at the merged `dev-md` + ZBL state.

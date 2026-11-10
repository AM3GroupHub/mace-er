# Bulk cells, slabs, molecules and charged systems

The long-range term is chosen **per frame** from its `pbc`, so periodic,
slab and isolated frames can share one training set, one batch and one
model.

| `pbc` | sum |
|---|---|
| `T T T` | 3D Ewald/PME: reciprocal sum − self term − neutralising background |
| two periodic, one open | the 3D sum plus the Yeh–Berkowitz slab correction (Ballenegger form for a charged slab); needs `slab_correction: true` |
| `F F F` | the isolated limit: `½ Σ_{i≠j} q_i q_j erf(α r_ij)/r_ij`, no cutoff, no self term |

## Molecules and clusters

The isolated sum is the same quantity as the periodic one in an infinitely
large box (a cluster in a cube of side L converges onto it as 1/L³), so a
model learns one physics across both. Its cost is O(N²). Two kernels
evaluate it:

| kernel | memory | derivatives |
|---|---|---|
| dense | every pair at once, O(N²) | any order (Hessians, force training) |
| chunked (`mace_lr.lr.isolated`) | blocks of rows against all atoms, O(chunk N) | first only: `create_graph=True` is refused |

On CUDA, from 1,024 atoms, the chunked kernel runs each block as one fused
reduction under `torch.compile` (a few seconds once per process and system
size).

Training and the ASE calculator choose with two `reciprocal` keys:
`isolated_kernel: auto` (the default) takes the dense kernel up to
`max_isolated_atoms` isolated atoms per batch (default 5,000) and the
chunked one beyond, so a 27,000-atom droplet evaluates; `dense` refuses a
batch above the cap; `chunked` always takes the chunked kernel. Force
training and Hessians need the dense kernel: use `dense` and keep the
isolated batch within the cap, or raise the cap if memory permits. The MD
engine ignores both keys and always runs the chunked kernel, in the model's
dtype ([md.md](md.md#clusters-and-molecules)).

## Charged systems

Put the total charge in `atoms.info["total_charge"]` (training data,
`mace_lr_eval_configs`) or `atoms.info["charge"]` (the ASE calculator accepts
either). The latent charges are projected exactly onto it, and the
background term keeps the periodic sum well defined. In the MD engine pass
`total_charge=` (or let `build_evaluator` read it from the atoms).

## Slabs

```yaml
reciprocal:
  alpha: 0.4
  method: pme
  mesh_spacing: 1.1
  slab_correction: true
  slab_open_axis_length: 480.0
```

- The frame's `pbc` marks the open axis (e.g. `T T F`). A slab frame with the
  correction off is refused.
- MACE stores an inflated cell row along the open axis for its own neighbour
  list. `slab_open_axis_length` tells the long-range term the length to use
  instead: give the slab plenty of vacuum, at least 1.5× the in-plane cell
  length (the correction's error falls as `exp(−2π L_vac / L_∥)`), and the
  slab may fill at most half of it.
- The slab is unwrapped around its vacuum gap automatically.
- A bulk-trained model can be evaluated on a slab: the correction is a
  runtime setting (`long_range={"slab_correction": True, ...}` in the
  calculator; the MD engine switches it on from the structure's `pbc`).
- The calculator's default `mesh_follow_cell="once"` sizes the slab's PME
  mesh from the periodic cell rows and `slab_open_axis_length`, at the same
  spacing rule as a bulk cell, so it needs that length; with
  `mesh_follow_cell="never"` the model's own mesh is kept.

With the correction, a polar 14 Å slab's energy is independent of the
open-axis length to 2e-5 eV between 40 and 160 Å; without it, it drifts by
10 %.

## Mixed training sets

One file can mix bulk, slab and molecular frames; set `pbc` per frame in the
extxyz header. Use heads ([training.md](training.md)) for different levels of
theory, not for different boundary conditions.

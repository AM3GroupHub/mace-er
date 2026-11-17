# Training

Training is MACE's own `mace_run_train` behind a thin wrapper,
`mace_lr_run_train`. Every MACE flag works unchanged; two are added:

- `--model MACELR` — the long-range model (MACE's own models still work);
- `--lr_arguments` — the `long_range` block: a YAML or JSON file, inline
  JSON, or a block nested in the `--config` file (next section).

```bash
mace_lr_run_train --name water --model MACELR --lr_arguments long_range.yaml \
  --train_file train.xyz --valid_file valid.xyz --test_file test.xyz \
  --E0s average --r_max 6.0 --num_interactions 1 --num_channels 64 --max_L 1 \
  --correlation 3 --max_ell 3 --pair_repulsion --distance_transform Agnesi \
  --loss weighted --energy_weight 1 --forces_weight 100 \
  --batch_size 4 --valid_batch_size 8 --lr 0.01 --ema --ema_decay 0.99 \
  --clip_grad 10 --default_dtype float64 --seed 1 --device cuda
```

## One file per run

MACE's parser also reads the flags from a YAML file (`--config`): the keys
are the flag names without the dashes, a switch such as `ema` or
`train_charge_head_only` takes `true`, and the `long_range` block can be
nested under `lr_arguments` instead of living in a file of its own. A flag on
the command line overrides the file, so one file per model plus `--seed` or
`--max_num_epochs` on the command line covers a sweep. The command above as a
file:

```yaml
# water.yaml
name: water
model: MACELR
train_file: train.xyz
valid_file: valid.xyz
test_file: test.xyz
E0s: average
r_max: 6.0
num_interactions: 1
num_channels: 64
max_L: 1
correlation: 3
max_ell: 3
pair_repulsion: true
distance_transform: Agnesi
loss: weighted
energy_weight: 1
forces_weight: 100
batch_size: 4
valid_batch_size: 8
lr: 0.01
ema: true
ema_decay: 0.99
clip_grad: 10
default_dtype: float64
seed: 1
lr_arguments:
  charge_net: {type: mlp, neuron: [64], charge_scale: 0.1}
  reciprocal: {alpha: 0.4, method: pme, mesh_dimensions: [10, 10, 10], spline_order: 6}
```

```bash
mace_lr_run_train --config water.yaml --device cuda
```

The other way round, a run without any file passes the block as inline JSON:
`--lr_arguments '{"charge_net": {"type": "mlp", "neuron": [64]}, "reciprocal": {"alpha": 0.4}}'`.
[examples/01-bulk](../examples/01-bulk/README.md) is one such file and shows
the inline form; [examples/02-sr-lr-ft](../examples/02-sr-lr-ft/README.md)
has one file per stage, two of them sharing a block file.

Data are MACE's extxyz files (`REF_energy`, `REF_forces`, optionally
`REF_stress`/`REF_virials`); a frame's total charge is read from
`atoms.info["total_charge"]` (default 0). No charge labels are needed.

The run writes MACE's usual outputs: `checkpoints/` (restartable with
`--restart_latest`), `<name>.model` (the pickled model), `results/` and
`logs/`. No `*_compiled.model` is written: MACELR cannot be TorchScripted.

## The `long_range` block

deepmd-lr's block, so a file can be shared between the two packages:

```yaml
charge_net:
  type: copy_readouts        # or: mlp
  charge_scale: 0.1          # 0.1 from scratch; 0.01 when adding charges to a trained model
  # neuron: [64, 64]         # mlp only
  # activation_function: silu
  # envelope: [0.5, 0.8]     # default; charges switched off at short contacts (covalent-radius sums)
reciprocal:
  alpha: 0.4                 # 1/A, or "auto" = round(2.4 / r_max, 2)
  method: pme                # pme | ewald | reference
  mesh_dimensions: [10, 10, 10]
  spline_order: 6
  # slab_correction: true    # for slabs, see systems.md
  # slab_open_axis_length: 480.0
heads_enabled: {pt_head: false}     # optional: switch the term off per head
charge_head_map: {mace: dft}        # optional: a head borrows another head's charges
charge_filter: [0.0035, 0.0015]     # optional: trained charge filter
sr_shift: mean                      # optional: mean | zero (short-range shift)
allow_unsafe_alpha: false           # optional
# dipole_net, induced_charge, induced_dipole: optional, see multipoles.md
```

### `charge_net`: the charge head

| `type` | what it is | when |
|---|---|---|
| `copy_readouts` (default) | one copy of every MACE energy readout (linear per layer, MLP on the last) | the natural choice for two or more interaction layers |
| `mlp` | one non-linear readout on the last layer's scalars, hidden width `neuron[-1]` | **one-layer models**: there the copied readout is linear in the invariants |

`charge_scale` multiplies the head's raw output; the charges then bypass
MACE's scale/shift and E0. In multi-head training an `mlp` head's
`neuron[-1]` must equal the energy readout's MLP width.

`envelope: [x_lo, x_hi]` (default `[0.5, 0.8]`) suppresses an atom's raw
charge at short contacts. Bounded radial functions do not prevent the
higher-order features and charge readouts from extrapolating to large
magnitudes under compression; the resulting electrostatic attraction can
overwhelm the repulsive wall. Before MD, check short contacts with a
compression scan of your own (one pair in a real frame, watching the short-
and long-range energy changes and the two charges).

For every edge `x = r_ij / (R_i + R_j)` with `R` the covalent radii (the
contact scale ZBL and the Agnesi transform use), a smooth step is 0 below
`x_lo` and 1 above `x_hi`, and the atom's raw charge is multiplied by the
product over its edges. Bonded pairs sit near `x = 1`, so with `x_hi` below
the shortest fitted contact nothing in the data range changes (the factor
is exactly 1 there); below `x_lo` the raw charge is exactly zero. The
projection onto the total charge runs afterwards and can give those atoms
nonzero final charges. This is not a bound on final charges or a guarantee
of a repulsive total energy: other atoms' charges and the learned
short-range residual still contribute, alongside ZBL.

Choose the window against the actual contact distances in your data;
the default is intended for water and may suppress ordinary contacts in
other materials. In water every observed runaway began once an O–H contact
dropped below about 0.62 covalent-radius sums (0.6 Å; the training data stop
at 0.90), so the window must have switched the charge off well before that:
`[0.5, 0.8]` and `[0.6, 0.9]` stop it, `[0.4, 0.7]` lets it through. The upper edge must lie inside `r_max` for every element
pair, otherwise adding or removing a neighbour would make the charges
discontinuous; invalid windows are rejected. The envelope is part of the
model (trained through, stored with it, a changed window is refused on
restart); `mace_lr_diagnose` reports the smallest factor on the data, which
should be 1. `envelope: null` switches it off. Models saved before the
envelope existed have none.

### `reciprocal`: the sum

| key | meaning |
|---|---|
| `alpha` | Ewald splitting parameter (1/Å). Fixed for the life of the model: it defines what the network learned (`erfc(α r)/r` below the cutoff). `auto` = `round(2.4 / r_max, 2)` |
| `method` | `pme` (training, O(N log N)), `ewald` (exact explicit sum, the reference for checking a mesh), `reference` (pure torch, slow, exactly self-consistent) |
| `mesh_dimensions` / `mesh_spacing` | PME mesh. Prefer fixed dimensions (smooth in the cell, required for NPT/stress) |
| `spline_order` | 3–6 (6 recommended; ≥ 7 is refused, nvalchemiops silently drops the sum there) |
| `k_cutoff` / `accuracy` | Ewald/reference truncation |
| `slab_correction`, `slab_open_axis_length` | slabs, see [systems.md](systems.md) |

Everything except `alpha` (and `charge_scale`) is a runtime choice and can be
changed after training, in the calculator or the MD engine.

## Choosing α and the mesh

α follows from the cutoff, the PME mesh from α, and
`mace_lr_diagnose --check-mesh` validates the mesh; the rules and the
numbers are in [conventions.md](conventions.md#choosing-α-and-the-mesh).

## A receptive field of one `r_max` (strictly local models)

A strictly local MACE, whose receptive field is `r_max`, is what the
multi-GPU MD engine can partition and what Born charges need. Two ways:

* `--num_interactions 1`: one interaction layer. Recommended with it:
  `--pair_repulsion` (ZBL) and `--distance_transform Agnesi`,
  `charge_net: {type: mlp}`, and `--model ScaleShiftMACE` (not `MACE`) for
  the short-range comparison model. `--use_last_readout_only` with one layer
  is refused (it leaves no readout).
* `--num_interactions N --interaction LocalResidualInteractionBlock`: MACE's
  first layer followed by N-1 *local* blocks. Stock MACE widens the field by
  one cutoff per layer because each layer reads its neighbours' learned
  features; the local block (Allegro / Vivace style) lets a neighbour
  contribute only its species and the edge geometry, and refines the centre's
  own features through their projections onto each edge direction, so depth
  adds body order and non-linearity without hops. Energy and charge heads,
  the envelope and the long-range term are unchanged. Use `--max_L 1` or
  higher (with scalar-only hidden irreps the local layers see no angles).
  `--interaction_first` must stay a MACE block. Such a model runs only through
  `MACELR` (not a plain `ScaleShiftMACE` built with the block), and foundation
  fine-tuning from or into a model with local blocks is refused for now.
  `mace_lr.model.receptive_hops(model)` reports the field in units of `r_max`.

## Several levels of theory (multi-head)

MACE's `--heads` work unchanged. One set of latent charges per head; α is
shared.

- `heads_enabled: {name: false}` switches the long-range term off for a head
  (MACE's replay head `pt_head` is off by default).
- `charge_head_map: {mace: dft}` makes head `mace` compute its charges with
  head `dft`'s charge model: two label sources, one charge model (deepmd-lr's
  `charge_same_as`). Reducing the model to one head (`mace_select_head`)
  keeps the owner's charges.

## Fine-tuning

`--foundation_model` works as in MACE. When the foundation is itself a MACELR
and MACE transfers the readouts (`--foundation_filter_elements True`, the
default), the charge head is transferred too, into every head of the new
model; a different `charge_scale` is absorbed into its weights. `alpha` must
match the foundation's. Adding charges to a short-range foundation starts a
fresh charge head — use `charge_scale: 0.01` so it does not disturb the
trained energies at the first step.

MACE reduces a multi-head foundation to one head (`--foundation_head`,
default: the first head) and copies that head's readouts into every head of
the new model. `--foundation_head all` keeps every head instead: when the
new model declares the foundation's heads (`--heads`, same names in the same
order), the readouts, scale and shift of each head and, from a MACELR
foundation, the charge head are copied as they are. This is the curriculum's
second stage for a model trained with several heads (one level of theory per
head, one charge model through `charge_head_map`): the SR stage with two
heads, then `train_charge_head_only` with `foundation_head: all`. Keep
`E0s: average` per head there rather than `E0s: foundation` (MACE's
`foundation` takes the first head's E0s for every head); the same training
files give the same averages.

### Charge head only (a curriculum stage)

`--train_charge_head_only` freezes everything except the charge head
(`charge_readouts`): the short-range model, E0, scale and shift keep the
foundation's values and leave the optimizer, so only the latent charges learn,
from the energy/force residual the long-range term has to explain. It needs
`--model MACELR` and `--foundation_model` (a `ScaleShiftMACE`, or a MACELR whose
charge head is then transferred). A joint fine-tune at a small learning rate
can follow, with the stage's `.model` as the next `--foundation_model`.
[examples/02-sr-lr-ft](../examples/02-sr-lr-ft/README.md) runs the whole
SR → LR → FT sequence on the 20-frame water set.

## Charge filter

```yaml
charge_filter: [0.0035, 0.0015]    # c_t, delta in e
```

Charges with `|q| ≤ c_t − δ` are set **exactly** to zero, those above
`c_t + δ` kept, with a smooth (C³) switch between, and the total charge is
restored on the atoms that keep charge. A bulk material whose atoms each
carry a small charge then carries none, so no spurious dipole builds up
across a thick slab. The filter is part of the model: applied in training
and in every simulation, saved in checkpoints (a restart with a different
filter is refused). Simulations may override it (`charge_filter=False` in the
calculator or the MD engine, `--charge_filter off` in `mace_lr_eval_configs`);
training may not.

## Neutrality penalty

The projection onto the total charge adds one constant to every atom of a
frame, `δ = (Q − Σ q_raw) / N`, so a constant in the raw charges is
invisible to the energy and each material's raw offset is left free. Where
two materials meet, different offsets turn into an interface dipole. The
penalty pins them (deepmd-lr's `ener_lr`):

```
--charge_shift_weight 100           # weight × mean δ²
--swa_charge_shift_weight 100       # in the SWA / stage-two loss (default: the same)
--charge_shift_loss mse             # or mae: weight × mean |δ|
```

Off by default; inference is unchanged (the projection still enforces the
total exactly).

## Optimiser

The charge head is its own parameter group; scale its learning rate with
`--lr_params_factors '{"charge_readouts_lr_factor": 0.1}'` (alongside MACE's
own factors). The readouts of latent dipoles and induced terms form one more
group, `multipoles_lr_factor`; 0 freezes them at their initial weights
([multipoles.md](multipoles.md)).

## cuEquivariance

With cuEquivariance installed ([installation.md](installation.md)),
`--enable_cueq True` trains with its fused kernels. The model is built (and
foundation weights loaded) as usual, converted, and trained; the saved
`.model` files are e3nn models — cuEquivariance models do not survive
pickling in cuequivariance-torch 0.12 — which the calculator and the MD
engine convert back on loading (by default on a GPU, or with
`enable_cueq=True`). Checkpoints keep the
cuEquivariance layout: restart them with `--enable_cueq True` as well.
Results are the same to round-off. `--only_cueq` and `--enable_oeq`
(OpenEquivariance) are refused for MACELR: use `--enable_cueq True`, or
train without.

## Restarts

`--restart_latest` works as in MACE. A changed `alpha`, `charge_scale` or
`charge_filter` in the YAML is refused when the checkpoint is loaded — those
define what the network learned. Mesh, method and slab settings may change.

## What to watch

The per-epoch results file (`results/<name>_run-<seed>_train.txt`, JSON
lines) adds, next to MACE's errors:

| key | meaning | look for |
|---|---|---|
| `lr_share_inter` | `|Σ E_lr| / |Σ E_inter|` | a stable fraction; a jump at the SWA switch is a warning sign |
| `mean_abs_q`, `max_abs_q` | charge magnitudes | charges that grow without bound |
| `frac_q_zero` | fraction of charges the filter switched off | with a filter |
| `rmse_qn` | rms projection shift | decreasing, with the neutrality penalty |

After training, `mace_lr_diagnose` ([evaluation.md](evaluation.md)) reports
the energy shares, per-element charges and the mesh check. The global sign
of the charges is unobservable (the energy is quadratic in them); the reports
flip it so the most electronegative element is negative.

## A short-range comparison model

Train the same command with `--model ScaleShiftMACE` and no `--lr_arguments`
(same seed and data) to measure what the long-range term buys. Both models
load in `LongRangeCalculator` and the MD engine.

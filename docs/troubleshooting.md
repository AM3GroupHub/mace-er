# Troubleshooting

Refusals are deliberate: each guards against a result that would be silently
wrong. The message names the fix; this page says why.

## Training

| message (abridged) | why | what to do |
|---|---|---|
| `alpha=… leaves erfc(alpha * r_max) = … (> 1e-02)` | the part of the Coulomb tail left to the network extends past its cutoff | raise `alpha` (`auto` = `round(2.4 / r_max, 2)`), or `allow_unsafe_alpha: true` |
| `the loaded state dict carries lr_alpha=…` / `lr_q_prefactor` / `lr_charge_filter` on `--restart_latest` | `alpha`, `charge_scale` and a trained charge filter define what the network learned | restore the YAML the run started with, or start a new run |
| `--lr_arguments is only meaningful with --model MACEER` | | add `--model MACEER` |
| `--charge_shift_weight needs --model MACEER` | only MACEER has charges | |
| `--use_last_readout_only True with --num_interactions 1` | one layer and that flag leave no readout at all | drop the flag |
| `charge_net.neuron[-1]=… must equal the energy readout MLP width` | multi-head `mlp` charge heads are sliced with the energy readouts' width | match `neuron[-1]` to `--MLP_irreps` |
| `MACEER does not support --enable_oeq` / `--only_cueq is not supported` | not supported for MACEER ([training.md](training.md#cuequivariance)) | `--enable_cueq True`, or train without |
| `a simulation-time charge filter override is set` | training with an override would train one model and save another | put the filter in `long_range.charge_filter` |
| `slab graph … fills …% of its open axis` | the slab correction needs vacuum | increase `slab_open_axis_length` |
| `2D-periodic … needs slab_correction: true` | a slab summed as a 3D crystal interacts with its images through the vacuum | set `slab_correction: true` |
| `Plotting failed: 'rmse_stress'` in the log | MACE's plot with `--loss stress` and no stress labels | harmless |

## Loading and evaluation

- **`torch.load` of a `.model` fails or gives a plain module**: `import mace_er`
  first (the calculator, the CLIs and the MD engine do it).
- **Device mismatch after `torch.load(map_location=...)`**: e3nn keeps some
  constants on the saving device; call `.to(device)` on the loaded model.
- **`MACE_charges` all near zero from `mace_eval_configs`**: MACE's own tool
  evaluates every frame at total charge 0 and has no long-range extras; use
  `mace_er_eval_configs`.
- **Energies differ slightly between PME and Ewald**: PME discretises the sum
  (1e-5–1e-4 relative at the recommended mesh). `mace_er_diagnose --check-mesh`
  measures it on your model's mesh.
- **A finite-difference force check is off by ~1e-7 relative with PME**:
  nvalchemiops' PME energy drops stencil weights below 1e-8 while its
  gradient does not (see [conventions.md](conventions.md)). Use `method:
  ewald` for tight checks.
- **`the number of inputs must match the number of inputs of the polynomial`**:
  a cuEquivariance model was pickled and reloaded; cuequivariance-torch 0.12
  does not survive that. mace-er saves e3nn files and rebuilds such models on
  load (`load_model`, `LongRangeCalculator`); elsewhere, use
  `mace_er.cueq.rebuild(model)`.
- **A cuEquivariance model runs 1.4–1.6× slower on `"cuda:1"` than on
  `"cuda"`, with 2.5× the memory**: mace-er 0.1.0 built the unfused
  convolution for a numbered device, and for a model already on a GPU passed
  to `build_evaluator` or `as_requested`. MACE's converter fuses only for the
  string `"cuda"` ([upstream.md](upstream.md)). Results are the same to
  round-off. `mace_er.cueq.fused_convolutions(model)` counts the fused
  convolutions and is zero for such a model. With mace-er 0.1.0, make GPU k
  current and load with the bare `"cuda"`.
- **NaN energies**: a zero or degenerate cell (nvalchemiops returns NaN
  without an error), or two atoms at the same position.

## MD

| message (abridged) | why | what to do |
|---|---|---|
| `this model's receptive field is N x r_max … partitioned engine builds a halo of one r_max` | the halo covers one cutoff; stock blocks at layers 2+ see further | one device, or `--num_interactions 1` / `--interaction LocalResidualInteractionBlock` |
| `Born charges and an external field need a receptive field of one r_max` | the Born tensor uses one VJP per edge, exact only for one hop | a one-layer model, or local blocks for layers 2+ |
| `charge_filter cannot be combined with Born charges` | the Born tensor is built from unfiltered charges | `charge_filter=False` |
| `atom i is … outside the cell along the open axis` | past the face the long-range sum puts the atom across the vacuum | more vacuum (`read_structure(..., vacuum=30.0)`) |
| `RelaxationError: … energy rose` / `topology` / `not converged` | the relaxation went somewhere the model should not go | pre-relax with a classical force field; `check=False` to accept |
| `MDInstabilityError` | the temperature passed `max_temperature` | smaller timestep, relax first, check short contacts (the charge envelope, [training.md](training.md)) |
| `a device ran out of memory, so the halo skin was reduced` | the halo was too large for the device | nothing; or `response_mode="recompute"` |
| a slow energy drift in NVE that does not shrink with the timestep | PME's energy/gradient culling floor | use a smaller drift budget, or `method: ewald` to confirm |

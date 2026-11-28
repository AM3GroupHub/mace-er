# 01-bulk: periodic water, joint model with local layers

20 frames of deepmd-lr's RPBE-D3 water (192 atoms, 12.429 Å cube, energies and
forces as `REF_energy`/`REF_forces`; converted from
`deepmd-lr/examples/01-bulk/train-H2O_RPBE-D3.xyz`).
A smoke example: it exercises the whole training path in about a minute on
the GB10, it does not produce a useful potential. The model has two
interaction layers, the second a `LocalResidualInteractionBlock`
(`interaction`), so the receptive field stays one `r_max` and the trained
model can be partitioned over several GPUs by the MD engine and gives Born
charges, like a one-layer model (see [docs/training.md](../../docs/training.md)).

The whole run is `train.yaml`: every key is a `mace_er_run_train` flag
without the leading dashes (MACE's parser reads the file through `--config`),
and deepmd-lr's `long_range` block is nested under `lr_arguments`. A flag on
the command line overrides the file; `train.sh` only adds the device.

```bash
./train.sh                                           # GPU; DEVICE=cpu ./train.sh for CPU
./train.sh --restart_latest --max_num_epochs 20      # flags override the file
mace_er_run_train --config train.yaml --device cuda  # what train.sh runs
mace_er_eval_configs --model water_lr.model --configs water_20frames.xyz --output eval.xyz --device cuda
mace_er_diagnose     --model water_lr.model --configs water_20frames.xyz --device cuda --check-mesh
```

The same run without any file: every flag on the command line and the block
as inline JSON.

```bash
mace_er_run_train --name water_lr --model MACEER \
  --lr_arguments '{"charge_net": {"type": "copy_readouts", "charge_scale": 0.1},
                   "reciprocal": {"alpha": 0.4, "method": "pme", "mesh_dimensions": [10, 10, 10],
                                  "spline_order": 6, "slab_correction": false}}' \
  --train_file water_20frames.xyz --valid_fraction 0.2 --E0s average \
  --r_max 6.0 --num_interactions 2 --interaction LocalResidualInteractionBlock \
  --num_channels 32 --max_L 1 --correlation 3 \
  --loss weighted --energy_weight 1.0 --forces_weight 100.0 --batch_size 4 --max_num_epochs 10 \
  --lr 0.01 --clip_grad 10.0 --default_dtype float64 --seed 1 --device cuda
```

The block is deepmd-lr's: α = 0.4 for `r_max` 6 Å, a fixed 10³ mesh
(1.24 Å ≤ 1/(2α)), spline order 6, `copy_readouts` head at `charge_scale` 0.1
(one readout per layer; for a one-layer model use `mlp`). `lr_arguments:
long_range.yaml` would read it from a file of its own instead, one deepmd-lr
can share ([02-sr-lr-ft](../02-sr-lr-ft/README.md) does that for the two
stages that use the same block). A short-range comparison model is a
`ScaleShiftMACE` without `lr_arguments` and without the `interaction` line
(stock MACE layers: the local block runs only inside MACEER, see
[docs/training.md](../../docs/training.md)).

What the run writes: `checkpoints/water_lr_run-1*.pt` (state dicts, restartable
with `--restart_latest`; a changed `alpha` in the file is refused on load),
`water_lr.model` (the pickled model; needs `import mace_er` or the
`LongRangeCalculator` to load), `results/water_lr_run-1_train.txt` (per-epoch
JSON lines including `lr_share_inter`, `mean_abs_q`, `max_abs_q`), `logs/`.
No `*_compiled.model` is produced: MACEER refuses TorchScript.

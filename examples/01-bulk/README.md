# 01-bulk: periodic water, joint model with local layers

20 frames of deepmd-lr's RPBE-D3 water (192 atoms, 12.429 Å cube, energies and
forces as `REF_energy`/`REF_forces`; produced by
`scripts/xyz_add_ref_keys.py` from `deepmd-lr/examples/01-bulk/train-H2O_RPBE-D3.xyz`).
A smoke example: it exercises the whole training path in about a minute on
the GB10, it does not produce a useful potential. The model has two
interaction layers, the second a `LocalResidualInteractionBlock`
(`--interaction`), so the receptive field stays one `r_max` and the trained
model can be partitioned over several GPUs by the MD engine and gives Born
charges, like a one-layer model (see [docs/training.md](../../docs/training.md)).

```bash
./train.sh                              # GPU; DEVICE=cpu ./train.sh for CPU
./train.sh --restart_latest --max_num_epochs 20
mace_lr_eval_configs --model water_lr.model --configs water_20frames.xyz --output eval.xyz --device cuda
mace_lr_diagnose     --model water_lr.model --configs water_20frames.xyz --device cuda --check-mesh
mace_lr_headroom     --configs water_20frames.xyz --r_max 6.0 --charges "O:-0.8,H:0.4"
```

`long_range.yaml` is deepmd-lr's block: α = 0.4 for `r_max` 6 Å, a fixed 10³
mesh (1.24 Å ≤ 1/(2α)), spline order 6, `copy_readouts` head at
`charge_scale` 0.1 (one readout per layer; for a one-layer model use `mlp`). The short-range model for a like-for-like comparison is the same command
with `--model ScaleShiftMACE` and no `--lr_arguments` (see
[docs/training.md](../../docs/training.md)).

What the run writes: `checkpoints/water_lr_run-1*.pt` (state dicts, restartable
with `--restart_latest`; a changed `alpha` in the YAML is refused on load),
`water_lr.model` (the pickled model; needs `import mace_lr` or the
`LongRangeCalculator` to load), `results/water_lr_run-1_train.txt` (per-epoch
JSON lines including `lr_share_inter`, `mean_abs_q`, `max_abs_q`), `logs/`.
No `*_compiled.model` is produced: MACELR refuses TorchScript.

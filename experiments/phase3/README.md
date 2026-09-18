# Phase 3 measurements (2026-09-18, GB10 sm_121, mace-lr env)

Behind the Phase 3 gates (`pytest tests/test_ase_calculator.py tests/test_cli_tools.py
tests/test_training_smoke.py tests/test_md_conservation.py --runslow`). The
training runs use `examples/01-bulk` (20 frames of 192-atom RPBE-D3 water,
r_max 6 Å, 2 layers, 32 channels, L_max 1, batch 4, `--loss stress` with no
stress labels, float64 unless stated).

| Gate | Quantity | Measured |
|---|---|---|
| T3.1 | 2 epochs end to end on the GPU (imports, warp compile, training, evaluation, save) | 25 s wall |
| T3.1 | validation loss, initial → epoch 1 | 15.08 → 14.31 |
| T3.1 | `--restart_latest` to epoch 3; restart with `alpha: 0.5` | resumes from `epoch-1.pt`; refused: "lr_alpha=0.4 ... built with alpha=0.5" |
| T3.1 | `--ema --swa --start_swa 1`, `mean_abs_q` per epoch | 0.0534 → 0.0580 → 0.0603 (8.6 %, 4 % steps; gate 20 %) |
| T3.1 | `--enable_cueq True` | refused (exit 1) |
| T3.1 | float32 and `--device cpu` one-epoch runs | pass |
| T3.2 | two heads, term on one (`heads_enabled: {no_lr: false}`) | `lr_head_enabled == [True, False]` after training |
| T3.3 | calculator vs `model.forward` (energy, forces, stress) | ≤ 1e-10 |
| T3.3 | `long_range={"method": "ewald"}` vs PME (tiny model, 6 Å cell, 24³) | rel 5e-14 of the total energy |
| T3.4 | NVE drift, 192 water, 300 K, 1 ps, untrained model + ZBL, PME 12³ | −0.0514 meV/atom/ps at 0.5 fs, −0.0019 at 0.25 fs (ratio 0.037; gates 1.0 and 0.3) |
| T3.5 | `mace_lr_eval_configs`, charged molecule Σ `MACE_charges` | 1.00000000 (extxyz keeps 8 significant digits: 1e-7 gate through the file) |
| T3.5 | `mace_lr_diagnose --check-mesh` on the model's 24³ mesh | max rel \|PME − Ewald\| 7.3e-8 (PASS) |
| T3.5 | `mace_lr_headroom --r_max 6` on the water frames | 26.5 % of the label force RMS for SPC-like charges (O −0.8, H +0.4); 0.01 % for an untrained model's charges |

Notes:

* `torch.load(..., map_location="cpu")` does **not** move e3nn's compiled
  Wigner constants; `MACECalculator` calls `.to(device)` after loading and so
  must every caller (the training smoke test learnt this the hard way).
* A float32 checkpoint stores `lr_alpha = 0.40000000596`; the post-load hook
  compares at the buffer's own precision (10 × machine epsilon).
* MACE logs "Plotting failed: 'rmse_stress'" when `--loss stress` is used on
  data without stress labels; harmless and not ours.
* Messages logged before `run_train.run()` sets up logging are dropped; the
  alias notice is printed to stderr instead.

# 02-sr-lr-ft: the SR → LR → FT curriculum

Trains a MACELR in three stages from energies and forces alone, on the 20
water frames of [01-bulk](../01-bulk/README.md). One YAML per stage holds
that stage's settings (`sr.yaml`, `lr.yaml`, `ft.yaml`; the keys are
`mace_lr_run_train`'s flags without the dashes), the LR and FT stages read
the same `long_range.yaml` (`lr_arguments: long_range.yaml`: α cannot change
between them), and `train.sh` runs the three in order on one device and ends
with the diagnostics of the final model. A smoke example (about three minutes
on a GPU); the full 589-frame water set used 600 / 400 / 300 epochs
(`max_num_epochs` in the three files).

```bash
./train.sh                       # GPU; DEVICE=cpu ./train.sh for CPU
./train.sh --max_num_epochs 50   # longer smoke; a flag applies to all three stages
```

| stage | file | model | what trains | learning rate |
|---|---|---|---|---|
| SR | `sr.yaml` | `water_sr.model` | a plain one-layer `ScaleShiftMACE` | 0.01 |
| LR | `lr.yaml` | `water_lr.model` | only the charge head, grafted onto the frozen SR model (`foundation_model: water_sr.model`, `train_charge_head_only: true`) | 0.01 |
| FT | `ft.yaml` | `water_ft.model` | everything, jointly, from the LR model (`foundation_model: water_lr.model`) | 0.001 |

This curriculum tests how initialization affects the division of energy between
the short-range model and electrostatics. In the water benchmark, joint training
from scratch produced nearly rigid charges and underestimated BEC anisotropy.
The LR stage on a converged SR model produced small charges; the FT stage then
allowed both contributions to adapt. This has not established a consistent BEC
improvement: the full-data runs gave Born-charge MAE 0.041 e for one seed and
0.055 e for another. Small charges alone do not establish a correct electrical
response, and exactly zero charges would give zero gradients through the
quadratic electrostatic energy.

What to look at. `mace_lr_diagnose` at the end prints the per-element charges,
the long-range energy share and the PME-versus-Ewald mesh check. On this smoke
run the SR stage is nowhere near converged (ten epochs on 16 frames, force RMSE
above 300 meV/Å), so its residual is large and electrostatic-looking: the LR
stage fits sizeable charges (about −0.68 e on O, a 15 % share) and the FT stage
makes them larger still (−0.85 e, 23 %). The curriculum's characteristic
behaviour needs a converged SR stage, as on the full data: there the LR stage
ends with charges of a few thousandths of an electron and a zero share, and the
FT stage grows them to 0.05–0.2 e on O with a 0.1–2 % share, against 0.5 e and
9 % for a joint-from-scratch model. `--train_charge_head_only` is described in
[docs/training.md](../../docs/training.md); the Born-charge evaluation against
DFT is an experiment script, not a package tool
([docs/evaluation.md](../../docs/evaluation.md)).

Outputs per stage as in 01-bulk: `checkpoints/`, `<name>.model`,
`results/<name>_run-1_train.txt`, `logs/`.

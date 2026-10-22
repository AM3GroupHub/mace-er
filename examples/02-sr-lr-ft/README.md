# 02-sr-lr-ft: the SR → LR → FT curriculum

Trains a MACELR in three stages from energies and forces alone, on the 20
water frames of [01-bulk](../01-bulk/README.md). A smoke example (about three
minutes on a GPU); the same script with `EPOCHS=600 LR_EPOCHS=400 FT_EPOCHS=300`
is the setting used on the full 589-frame water set.

```bash
./train.sh                 # GPU; DEVICE=cpu ./train.sh for CPU
EPOCHS=50 ./train.sh       # longer smoke; LR_EPOCHS / FT_EPOCHS override per stage
```

| stage | model | what trains | learning rate |
|---|---|---|---|
| SR | `water_sr.model` | a plain one-layer `ScaleShiftMACE` | 0.01 |
| LR | `water_lr.model` | only the charge head, grafted onto the frozen SR model (`--foundation_model water_sr.model --train_charge_head_only`) | 0.01 |
| FT | `water_ft.model` | everything, jointly, from the LR model | 0.001 |

Why three stages. Trained jointly from scratch, the charge head settles on large,
nearly rigid charges whose response to the environment is too weak, so Born
effective charges come out 30 % too small in their anisotropic part. The LR
stage is deliberately uninformative: fitted to the residual of a converged
short-range model, the head switches the long-range term off (charges of a few
thousandths of an electron). The FT stage then lets the charges grow from zero
only where they lower the energy and force loss, which gives the most
responsive charges of any E/F-only recipe tried (on the full water set: Born
charge MAE 0.041 e against DFT with one seed, 0.055 e with another; the static
charge magnitude the fine-tune settles on is seed dependent, and the Born
charge quality follows it).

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

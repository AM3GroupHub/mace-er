#!/usr/bin/env bash
# SR -> LR -> FT: the three-stage curriculum that trains a MACELR without any
# charge or Born-charge labels (energies and forces only).
#
#   SR  water_sr   plain ScaleShiftMACE, one interaction layer
#   LR  water_lr   the charge head grafted on, trained alone on the frozen SR model
#   FT  water_ft   everything unfrozen, joint fine-tune at a small learning rate
#
# A smoke run on the 20 water frames of 01-bulk (about three minutes on a GPU);
# EPOCHS=600 LR_EPOCHS=400 FT_EPOCHS=300 is the setting used on the full data.
# Every flag is stock mace_run_train except --model MACELR, --lr_arguments and
# --train_charge_head_only.
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${DEVICE:-cuda}
EPOCHS=${EPOCHS:-10}             # SR stage
LR_EPOCHS=${LR_EPOCHS:-$EPOCHS}  # LR stage (head only)
FT_EPOCHS=${FT_EPOCHS:-$EPOCHS}  # FT stage (joint)
DATA=../01-bulk/water_20frames.xyz

COMMON=(
  --train_file "$DATA" --valid_fraction 0.2
  --r_max 6.0 --num_interactions 1 --num_channels 32 --max_L 1 --correlation 3
  --loss weighted --energy_weight 1.0 --forces_weight 100.0
  --batch_size 4 --clip_grad 10.0 --default_dtype float64
  --device "$DEVICE" --seed 1
)

# SR: short-range only. E0s are fitted here and inherited by the next stages.
mace_lr_run_train --name water_sr --model ScaleShiftMACE --E0s average \
  --lr 0.01 --max_num_epochs "$EPOCHS" "${COMMON[@]}"

# LR: the trained SR model becomes the foundation; only the charge head trains.
# On the converged water benchmark this stage produced small charges. The
# short smoke run need not do so; inspect the diagnostics rather than assuming it.
mace_lr_run_train --name water_lr --model MACELR --lr_arguments long_range.yaml \
  --foundation_model water_sr.model --multiheads_finetuning False --E0s foundation \
  --train_charge_head_only --lr 0.01 --max_num_epochs "$LR_EPOCHS" "${COMMON[@]}"

# FT: everything trains, from the LR model, at a tenth of the learning rate.
# Small, nonzero charges can grow as both contributions adapt to the E/F loss.
mace_lr_run_train --name water_ft --model MACELR --lr_arguments long_range.yaml \
  --foundation_model water_lr.model --multiheads_finetuning False --E0s foundation \
  --lr 0.001 --max_num_epochs "$FT_EPOCHS" "${COMMON[@]}"

mace_lr_diagnose --model water_ft.model --configs "$DATA" --device "$DEVICE" --check-mesh

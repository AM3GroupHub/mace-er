#!/usr/bin/env bash
# SR -> LR -> FT: the three-stage curriculum that trains a MACELR without any
# charge or Born-charge labels (energies and forces only). One YAML per stage
# holds that stage's settings (sr.yaml, lr.yaml, ft.yaml; the LR and FT stages
# share long_range.yaml); this script runs them in order on one device and
# ends with the diagnostics of the final model.
#
#   SR  water_sr   plain ScaleShiftMACE, one interaction layer
#   LR  water_lr   the charge head grafted on, trained alone on the frozen SR model
#   FT  water_ft   everything unfrozen, joint fine-tune at a small learning rate
#
# A smoke run on the 20 water frames of 01-bulk (about three minutes on a GPU).
# A flag on the command line overrides the files for all three stages
# (./train.sh --max_num_epochs 50); the full-data epochs are noted in the files.
set -euo pipefail
cd "$(dirname "$0")"
DEVICE=${DEVICE:-cuda}
DATA=../01-bulk/water_20frames.xyz

# SR: short-range only. E0s are fitted here and inherited by the next stages.
mace_lr_run_train --config sr.yaml --device "$DEVICE" "$@"

# LR: the trained SR model becomes the foundation; only the charge head trains.
# On the converged water benchmark this stage produced small charges. The
# short smoke run need not do so; inspect the diagnostics rather than assuming it.
mace_lr_run_train --config lr.yaml --device "$DEVICE" "$@"

# FT: everything trains, from the LR model, at a tenth of the learning rate.
# Small, nonzero charges can grow as both contributions adapt to the E/F loss.
mace_lr_run_train --config ft.yaml --device "$DEVICE" "$@"

mace_lr_diagnose --model water_ft.model --configs "$DATA" --device "$DEVICE" --check-mesh

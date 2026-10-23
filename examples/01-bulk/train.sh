#!/usr/bin/env bash
# Joint short-range + long-range MACE on 20 frames of RPBE-D3 water (192 atoms,
# 12.429 A cube) -- a smoke run, not a benchmark. Two layers, the second a
# strictly local block, so the receptive field stays one r_max and the model
# partitions in the MD engine. Every flag is stock mace_run_train except
# --model MACELR, --lr_arguments and --interaction LocalResidualInteractionBlock.
set -euo pipefail
cd "$(dirname "$0")"
mace_lr_run_train \
  --name water_lr \
  --model MACELR \
  --lr_arguments long_range.yaml \
  --train_file water_20frames.xyz \
  --valid_fraction 0.2 \
  --E0s average \
  --r_max 6.0 \
  --num_interactions 2 \
  --interaction LocalResidualInteractionBlock \
  --num_channels 32 \
  --max_L 1 \
  --correlation 3 \
  --batch_size 4 \
  --max_num_epochs 10 \
  --loss weighted --energy_weight 1.0 --forces_weight 100.0 \
  --lr 0.01 --clip_grad 10.0 \
  --default_dtype float64 \
  --device "${DEVICE:-cuda}" \
  --seed 1 \
  "$@"

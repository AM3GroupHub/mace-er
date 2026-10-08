#!/usr/bin/env bash
# SiC (Si/diamond) two-stage MACELR recipe, reduced (roadmap B.6).
#   bash train.sh stage1    # distill: 100 epochs, batch 2, neutrality penalty 100
#   bash train.sh stage2    # dft + mace heads from the stage-1 model, 60 epochs
# Overrides: LAYERS (1; 2 if DP1 chose two layers), EPOCHS1, EPOCHS2, WORK,
# DATA (data), CHANNELS (64), DTYPE (float64), DEVICE (cuda).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/admin/miniforge3/envs/mace-lr/bin/python}
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
WORK=${WORK:-work}
DATA=${DATA:-data}
LAYERS=${LAYERS:-1}
CHANNELS=${CHANNELS:-64}
DTYPE=${DTYPE:-float64}
DEVICE=${DEVICE:-cuda}
echo "mace_lr @ $(git -C ../../.. rev-parse --short HEAD), layers $LAYERS"

COMMON=(
  --model MACELR --num_interactions "$LAYERS"
  --r_max 6.0 --num_channels "$CHANNELS" --max_L 1 --correlation 3 --max_ell 3
  --pair_repulsion --distance_transform Agnesi
  --loss weighted --energy_weight 1 --forces_weight 100
  --batch_size 2 --valid_batch_size 2
  --ema --ema_decay 0.99 --clip_grad 10
  --error_table PerAtomMAE --default_dtype "$DTYPE" --seed 1 --save_cpu --device "$DEVICE"
  --charge_shift_weight 100
)

case "${1:-}" in
  stage1)
    $PY -m mace_lr.cli.run_train --name sic_s1 --work_dir "$WORK/sic_s1" \
      --lr_arguments lr_stage1.yaml \
      --train_file "$DATA/distill_train.xyz" --valid_file "$DATA/distill_valid.xyz" \
      --E0s average --lr 0.01 --max_num_epochs "${EPOCHS1:-100}" \
      "${COMMON[@]}" "${@:2}"
    ;;
  stage2)
    HEADS="{'dft': {'train_file': '$DATA/dft_train.xyz', 'valid_file': '$DATA/dft_valid.xyz', 'E0s': 'average'}, 'mace': {'train_file': '$DATA/mace_train.xyz', 'valid_file': '$DATA/mace_valid.xyz', 'E0s': 'average'}}"
    $PY -m mace_lr.cli.run_train --name sic_s2 --work_dir "$WORK/sic_s2" \
      --lr_arguments lr_stage2.yaml \
      --foundation_model "$WORK/sic_s1/sic_s1.model" --multiheads_finetuning False \
      --heads "$HEADS" \
      --lr 0.001 --max_num_epochs "${EPOCHS2:-60}" \
      "${COMMON[@]}" "${@:2}"
    ;;
  *) echo "usage: train.sh stage1|stage2 [extra mace_run_train flags]" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
# Phase A training queue (roadmap A.3): five arms, sequential, on one GPU.
#
#   A1 w1_sr     ScaleShiftMACE, 1 layer
#   A2 w1_lr     MACELR, 1 layer, copy_readouts (linear) charge head
#   A3 w1_lrmlp  MACELR, 1 layer, mlp [64, 64] charge head
#   A4 w2_sr     ScaleShiftMACE, 2 layers
#   A5 w2_lr     MACELR, 2 layers, copy_readouts charge head
#
# Every arm: 64 channels, max_L 1 (a no-op at one layer), correlation 3,
# max_ell 3, r_max 6 A, ZBL pair repulsion, Agnesi transform, E0s averaged,
# weighted E+F loss (1 : 100), batch 4, lr 0.01, EMA 0.99, clip 10, float64,
# seed 1, 600 epochs (148 steps each) on data/{train_589,valid_65,test_100}.xyz.
#
# Skips an arm whose .model exists; restarts from the latest checkpoint when
# one exists; runs `mace_lr_diagnose --check-mesh` after each long-range arm.
#
#   cd benchmarks/phase_a && nohup bash run_queue.sh > work/queue.log 2>&1 &
#   ARMS="w1_sr w1_lr" EPOCHS=5 bash run_queue.sh      # a short rehearsal
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/admin/miniforge3/envs/mace-lr/bin/python}
# Import the checkout this script lives in, not the editable install: the
# queue is meant to run from a frozen git worktree while development goes on.
export PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
echo "mace_lr from: $($PY -c 'import mace_lr, os; print(os.path.dirname(mace_lr.__file__))') @ $(git -C ../.. rev-parse --short HEAD)"
WORK=${WORK:-work}
EPOCHS=${EPOCHS:-600}
ARMS=${ARMS:-"w1_sr w1_lr w1_lrmlp w2_sr w2_lr"}
mkdir -p "$WORK" results

COMMON=(
  --train_file data/train_589.xyz
  --valid_file data/valid_65.xyz
  --test_file data/test_100.xyz
  --r_max 6.0 --num_channels 64 --max_L 1 --correlation 3 --max_ell 3
  --pair_repulsion --distance_transform Agnesi
  --E0s average
  --loss weighted --energy_weight 1 --forces_weight 100
  --batch_size 4 --valid_batch_size 8
  --lr 0.01 --ema --ema_decay 0.99 --clip_grad 10
  --error_table PerAtomMAE
  --default_dtype float64 --seed 1 --save_cpu --device cuda
  --max_num_epochs "$EPOCHS"
)

arm_args() {
  case "$1" in
    w1_sr)    echo "--model ScaleShiftMACE --num_interactions 1" ;;
    w1_lr)    echo "--model MACELR --lr_arguments lr_copy.yaml --num_interactions 1" ;;
    w1_lrmlp) echo "--model MACELR --lr_arguments lr_mlp.yaml --num_interactions 1" ;;
    w2_sr)    echo "--model ScaleShiftMACE --num_interactions 2" ;;
    w2_lr)    echo "--model MACELR --lr_arguments lr_copy.yaml --num_interactions 2" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}

stamp() { date "+%Y-%m-%d %H:%M:%S"; }

if [ ! -f results/time_step.json ]; then
  echo "[$(stamp)] timing probe"
  $PY time_step.py --device cuda
fi

for arm in $ARMS; do
  dir="$WORK/$arm"
  if [ -f "$dir/$arm.model" ]; then
    echo "[$(stamp)] $arm: model exists, skipping"
    continue
  fi
  restart=()
  if compgen -G "$dir/checkpoints/${arm}_run-1_epoch-*.pt" > /dev/null; then
    restart=(--restart_latest)
    echo "[$(stamp)] $arm: restarting from the latest checkpoint"
  fi
  mkdir -p "$dir"
  echo "[$(stamp)] $arm: start ($(arm_args "$arm"))"
  # shellcheck disable=SC2046
  $PY -m mace_lr.cli.run_train --name "$arm" --work_dir "$dir" \
    $(arm_args "$arm") "${COMMON[@]}" "${restart[@]}"
  echo "[$(stamp)] $arm: done"
  if [[ "$arm" == *lr* ]]; then
    $PY -m mace_lr.cli.diagnose --model "$dir/$arm.model" --configs data/test_100.xyz \
      --device cuda --max_frames 20 --check-mesh --json "results/${arm}_diagnose.json" \
      || echo "[$(stamp)] $arm: diagnose FAILED (exit $?)"
  fi
done
echo "[$(stamp)] queue finished"

#!/usr/bin/env bash
# Si/diamond interface data (deepmd-lr experiments/nemd/dataset) -> extxyz.
# Heads are label sources, not boundaries: slab (TTF) and bulk (TTT) frames go
# into the same file and MACELR dispatches per graph on `pbc`.
#   stage 1 (distill, MACE-MH-1 labels):  data/distill_{train,valid}.xyz
#   stage 2 DFT head (r2SCAN):            data/dft_{train,valid}.xyz
#   stage 2 MACE head (replay):           data/mace_{train,valid}.xyz
# blind_test/ is never read.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/admin/miniforge3/envs/mace-lr/bin/python}
SRC=${SRC:-/home/admin/storage/repo/deepmd-lr/experiments/nemd/dataset}
CONVERT=../../../scripts/deepmd_npy_to_extxyz.py
mkdir -p data
convert() {  # out part split
  local out=$1 part=$2 split=$3
  rm -f "$out"
  for pbc in ttt ttf; do
    # shellcheck disable=SC2086
    $PY $CONVERT "$out" $SRC/$part/$pbc/$split/* --pbc "${pbc^^}" --config_type "$pbc" --append
  done
}
convert data/distill_train.xyz distill train
convert data/distill_valid.xyz distill valid_monitor
convert data/dft_train.xyz finetune/dft train
convert data/dft_valid.xyz finetune/dft valid_monitor
convert data/mace_train.xyz finetune/replay train
convert data/mace_valid.xyz finetune/replay valid_monitor
md5sum data/*.xyz > data/MD5SUMS

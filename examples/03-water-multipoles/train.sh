#!/usr/bin/env bash
# The smoke run is train.yaml; this only picks the device. Flags override the
# file: ./train.sh --max_num_epochs 20. The production run:
# mace_lr_run_train --config water-uiu.yaml --device cuda
set -euo pipefail
cd "$(dirname "$0")"
mace_lr_run_train --config train.yaml --device "${DEVICE:-cuda}" "$@"

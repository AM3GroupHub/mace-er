#!/usr/bin/env bash
# The run is train.yaml; this only picks the device. Flags override the file:
# ./train.sh --max_num_epochs 20, ./train.sh --restart_latest.
set -euo pipefail
cd "$(dirname "$0")"
mace_er_run_train --config train.yaml --device "${DEVICE:-cuda}" "$@"

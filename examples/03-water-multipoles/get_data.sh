#!/usr/bin/env bash
# The paper's water data, from ChengUCB/extended_les_fit at d407ec5: training and
# test frames (energies and forces, RPBE-D3), DFT Born charges (h2o_bec.xyz),
# PBE polarizabilities (water_bulk_alpha.xyz) and the MD start (liquid-64.xyz).
set -euo pipefail
cd "$(dirname "$0")"
base=https://raw.githubusercontent.com/ChengUCB/extended_les_fit/d407ec51c23ffd312fe453f14eded9c787ab0d7d
for f in train-H2O_RPBE-D3.xyz test-H2O_RPBE-D3.xyz h2o_bec.xyz water_bulk_alpha.xyz; do
    curl -fsSL -o "$f" "$base/data-sets/$f"
done
curl -fsSL -o liquid-64.xyz "$base/MD_simulations/water/liquid-64.xyz"
ls -l train-H2O_RPBE-D3.xyz test-H2O_RPBE-D3.xyz h2o_bec.xyz water_bulk_alpha.xyz liquid-64.xyz

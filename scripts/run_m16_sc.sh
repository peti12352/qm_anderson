#!/bin/bash
# SC large-width dilution run at the published validation energy.
# Set M, L, and N after the length-convergence gate; defaults are conservative.
set -euo pipefail
PY="${PY:-LLM_chaos}"
M="${M:-16}"
L="${L:-20000}"
N="${N:-500}"
exec "$PY" runs/llm_chaos_scan.py \
  --lattice sc --mode dilution --M "$M" --E 3.1 \
  --L "$L" --n-real "$N" --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --minimum 0.48 --maximum 0.54 --n-values 13 \
  --output "data/sc_dilution_E3p1_M${M}.h5" \
  --checkpoint-dir "data/checkpoints/sc_dilution_E3p1_M${M}"

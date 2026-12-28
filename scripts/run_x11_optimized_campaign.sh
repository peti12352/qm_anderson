#!/bin/bash
# Optimized Tesla T4 production queue (positive-mode thin QR).
set -euo pipefail
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
cd "$(dirname "$0")/.."

# Finish the SC M=12 matched L=20000/Vabs=1e7 control (p=0.50 imported).
"$PY" runs/llm_chaos_scan.py \
  --lattice sc --mode dilution --M 12 --E 3.1 \
  --L 20000 --n-real 100 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes \
  --values 0.50,0.505,0.51,0.515 \
  --output data/sc_dilution_M12_matched_controls.h5 \
  --checkpoint-dir data/checkpoints/sc_dilution_M12_matched_controls

# SC dilution size-convergence production at M=14.
"$PY" runs/llm_chaos_scan.py \
  --lattice sc --mode dilution --M 14 --E 3.1 \
  --L 20000 --n-real 500 --batch-size 25 --qr-interval 2 --absent-energy 1e7 \
  --positive-modes \
  --values 0.48,0.485,0.49,0.495,0.50,0.505,0.51,0.515,0.52,0.525,0.53,0.535,0.54 \
  --output data/sc_dilution_E3p1_M14_production.h5 \
  --checkpoint-dir data/checkpoints/sc_dilution_E3p1_M14_production

# Primary BCC dilution production at E=4.13, M=9,11,13.
E=4.13 M_LIST=9,11,13 \
P_VALUES=0.45,0.455,0.46,0.465,0.47,0.475,0.48,0.485,0.49,0.495,0.50,0.505,0.51,0.515,0.52,0.525,0.53,0.535,0.54,0.545,0.55 \
  bash scripts/run_bcc_dilution_production.sh

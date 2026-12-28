#!/bin/bash
# Optimized DGX Spark production queue (positive-mode thin QR).
set -euo pipefail
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
cd "$(dirname "$0")/.."

# Finish BCC Anderson M=11 (W=20.3 and W=20.45 are imported checkpoints).
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode anderson --M 11 --E 0 \
  --L 20000 --n-real 200 --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --positive-modes \
  --values 20.3,20.45,20.6,20.75,20.9,21.05,21.2,21.35,21.5 \
  --output data/bcc_anderson_M11_L20000.h5 \
  --checkpoint-dir data/checkpoints/bcc_anderson_M11_L20000

# BCC Anderson M=13 with full-QR (qr_interval=1) as the conservative control.
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode anderson --M 13 --E 0 \
  --L 20000 --n-real 200 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes \
  --values 20.3,20.45,20.6,20.75,20.9,21.05,21.2,21.35,21.5 \
  --output data/bcc_anderson_M13_L20000.h5 \
  --checkpoint-dir data/checkpoints/bcc_anderson_M13_L20000

# BCC dilution E=4.13 fourth precision width M=15.
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 4.13 \
  --L 20000 --n-real 200 --batch-size 10 --qr-interval 2 --absent-energy 1e7 \
  --positive-modes \
  --values 0.45,0.46,0.47,0.48,0.49,0.50,0.51,0.52,0.53,0.54,0.55 \
  --output data/bcc_dilution_E4p13_M15.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4p13_M15

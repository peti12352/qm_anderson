#!/bin/bash
# Fixed ~66h+ T4 queue: full-QR E=3.1 production, full-QR E=4.13 M=13,
# then a third-energy pilot and M=13 production.  All grids are fixed.
set -euo pipefail
WAIT_PID="${1:?usage: run_x11_66h_queue.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

E31_VALUES=0.25,0.275,0.30,0.325,0.35,0.375,0.40,0.425,0.45,0.475,0.50
E413_VALUES=0.67,0.68,0.69,0.70,0.71,0.72,0.73,0.74,0.75,0.76
E55_VALUES=0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85

echo "T4 queue: E=3.1 M=9,11,13 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13 --E 3.1 \
  --L 20000 --n-real 500 --batch-size 50 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E31_VALUES" \
  --output data/bcc_dilution_E3.1_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_fullqr_production

echo "T4 queue: E=4.13 M=13 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 13 --E 4.13 \
  --L 20000 --n-real 500 --batch-size 50 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E413_VALUES" \
  --output data/bcc_dilution_E4.13_M13_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M13_fullqr_production

echo "T4 queue: E=5.5 full-QR pilot M=9,11,13"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13 --E 5.5 \
  --L 20000 --n-real 100 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E55_VALUES" \
  --output data/bcc_dilution_E5.5_fullqr_pilot_M9M11M13.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E5.5_fullqr_pilot_M9M11M13

echo "T4 queue: E=5.5 M=13 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 13 --E 5.5 \
  --L 20000 --n-real 200 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E55_VALUES" \
  --output data/bcc_dilution_E5.5_M13_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E5.5_M13_fullqr_production

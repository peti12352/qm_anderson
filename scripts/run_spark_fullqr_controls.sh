#!/bin/bash
# Full-QR controls after the BCC E=3.1 M=15 two-step anomaly.
set -euo pipefail
WAIT_PID="${1:?usage: run_spark_fullqr_controls.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

echo "Full-QR BCC E=3.1 all-width pilot"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13,15 --E 3.1 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.50,0.60,0.70,0.80 \
  --output data/bcc_dilution_E3.1_fullqr_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_fullqr_pilot

echo "Full-QR BCC E=4.13 M=13/M=15 controls"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 13 --E 4.13 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.72 \
  --output data/bcc_dilution_E4.13_M13_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M13_fullqr_check
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 4.13 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.70,0.72,0.74 \
  --output data/bcc_dilution_E4.13_M15_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M15_fullqr_check

#!/bin/bash
# Diagnostic controls for the anomalous BCC E=3.1 large-width curves.
set -euo pipefail
WAIT_PID="${1:?usage: run_spark_bcc_e31_diagnostics.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

echo "Full-QR control at M=15, E=3.1"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 3.1 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.60,0.80 \
  --output data/bcc_dilution_E3.1_M15_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_M15_fullqr_check

echo "Vacancy-regulator control at M=15, E=3.1"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 3.1 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 2 --absent-energy 1e8 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.60,0.80 \
  --output data/bcc_dilution_E3.1_M15_vabs_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_M15_vabs_check

#!/bin/bash
# Low-p full-QR BCC E=3.1 pilot to locate the true crossing.
set -euo pipefail
WAIT_PID="${1:?usage: run_spark_e31_fullqr_lowp.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

echo "Low-p full-QR BCC E=3.1 pilot"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13,15 --E 3.1 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.25,0.35,0.45 \
  --output data/bcc_dilution_E3.1_fullqr_lowp_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_fullqr_lowp_pilot

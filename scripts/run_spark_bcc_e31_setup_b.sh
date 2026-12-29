#!/bin/bash
# Spark Setup B: after BCC E=4.13 M=15, locate the BCC E=3.1 crossing
# with larger widths, then run a broad M=15 production scan.  The broad grid
# is deliberately conservative; refine it after the pilot is analyzed.
set -euo pipefail
WAIT_PID="${1:?usage: run_spark_bcc_e31_setup_b.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
P_VALUES=0.25,0.275,0.30,0.325,0.35,0.375,0.40,0.425,0.45
echo "Waiting for PID ${WAIT_PID} before BCC E=3.1 Setup B"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

echo "Starting BCC E=3.1 larger-width pilot"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13,15 --E 3.1 \
  --L 20000 --n-real 100 --batch-size 25 --qr-interval 2 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$P_VALUES" \
  --output data/bcc_dilution_E3.1_large_width_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_large_width_pilot

echo "Starting BCC E=3.1 M=15 broad production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 3.1 \
  --L 20000 --n-real 200 --batch-size 10 --qr-interval 2 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$P_VALUES" \
  --output data/bcc_dilution_E3.1_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_production

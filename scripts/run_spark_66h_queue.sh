#!/bin/bash
# Fixed ~66h+ Spark queue: full-QR production for the two primary BCC energies,
# then a third-energy pilot and M=15 production.  No runtime grid inference is
# used; every range below is fixed and checkpointed.
set -euo pipefail
WAIT_PID="${1:?usage: run_spark_66h_queue.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

E413_VALUES=0.67,0.68,0.69,0.70,0.71,0.72,0.73,0.74,0.75,0.76
E31_VALUES=0.25,0.275,0.30,0.325,0.35,0.375,0.40,0.425,0.45,0.475,0.50
E55_VALUES=0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85

echo "Spark queue: E=4.13 M=15 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 4.13 \
  --L 20000 --n-real 200 --batch-size 10 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E413_VALUES" \
  --output data/bcc_dilution_E4.13_M15_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M15_fullqr_production

echo "Spark queue: E=3.1 M=15 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 3.1 \
  --L 20000 --n-real 200 --batch-size 10 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E31_VALUES" \
  --output data/bcc_dilution_E3.1_M15_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E3.1_M15_fullqr_production

echo "Spark queue: E=5.5 full-QR pilot"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9,11,13,15 --E 5.5 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E55_VALUES" \
  --output data/bcc_dilution_E5.5_fullqr_pilot.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E5.5_fullqr_pilot

echo "Spark queue: E=5.5 M=15 full-QR production"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 15 --E 5.5 \
  --L 20000 --n-real 200 --batch-size 10 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values "$E55_VALUES" \
  --output data/bcc_dilution_E5.5_M15_fullqr_production.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E5.5_M15_fullqr_production

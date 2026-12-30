#!/bin/bash
# Full-QR spot checks for the T4 BCC E=4.13 production widths.
set -euo pipefail
WAIT_PID="${1:?usage: run_x11_e413_fullqr_controls.sh WAIT_PID}"
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
export PY
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done

echo "Full-QR BCC E=4.13 M=9 control"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 9 --E 4.13 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.72 \
  --output data/bcc_dilution_E4.13_M9_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M9_fullqr_check

echo "Full-QR BCC E=4.13 M=11 control"
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M 11 --E 4.13 \
  --L 20000 --n-real 50 --batch-size 25 --qr-interval 1 --absent-energy 1e7 \
  --positive-modes --key-mode matched --matched-max-width 16 \
  --values 0.72 \
  --output data/bcc_dilution_E4.13_M11_fullqr_check.h5 \
  --checkpoint-dir data/checkpoints/bcc_dilution_E4.13_M11_fullqr_check

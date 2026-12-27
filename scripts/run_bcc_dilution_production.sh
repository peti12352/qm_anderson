#!/bin/bash
# BCC dilution production.  Parameters are intentionally overridable so the
# pilot analysis can set the final energy and p grid before this script starts.
set -euo pipefail
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
E="${E:-3.1}"
M_LIST="${M_LIST:-7,9,11,13}"
P_VALUES="${P_VALUES:-0.30,0.32,0.34,0.36,0.38,0.40,0.42,0.44,0.46,0.48,0.50,0.52,0.54}"
L="${L:-20000}"
N="${N:-500}"
cd "$(dirname "$0")/.."
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M "$M_LIST" --E "$E" \
  --L "$L" --n-real "$N" --batch-size 50 --qr-interval 2 --absent-energy 1e7 \
  --values "$P_VALUES" \
  --output "data/bcc_dilution_E${E}_production.h5" \
  --checkpoint-dir "data/checkpoints/bcc_dilution_E${E}_production"

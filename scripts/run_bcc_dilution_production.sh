#!/bin/bash
# BCC dilution production.  Parameters are intentionally overridable so the
# pilot analysis can set the final energy and p grid before this script starts.
set -euo pipefail
PY="${PY:-/home/grego/LLM_chaos_lab/x11/.pixi/envs/default/bin/LLM_chaos}"
E="${E:-4.13}"
M_LIST="${M_LIST:-9,11,13}"
P_VALUES="${P_VALUES:-0.45,0.455,0.46,0.465,0.47,0.475,0.48,0.485,0.49,0.495,0.50,0.505,0.51,0.515,0.52,0.525,0.53,0.535,0.54,0.545,0.55}"
L="${L:-20000}"
N="${N:-500}"
BATCH_SIZE="${BATCH_SIZE:-50}"
KEY_MODE="${KEY_MODE:-legacy}"
MATCHED_MAX_WIDTH="${MATCHED_MAX_WIDTH:-32}"
TRANSFER_APPLICATION="${TRANSFER_APPLICATION:-dense}"
cd "$(dirname "$0")/.."
"$PY" runs/llm_chaos_scan.py \
  --lattice bcc --mode dilution --M "$M_LIST" --E "$E" \
  --L "$L" --n-real "$N" --batch-size "$BATCH_SIZE" --qr-interval 2 --absent-energy 1e7 \
  --positive-modes --key-mode "$KEY_MODE" --matched-max-width "$MATCHED_MAX_WIDTH" \
  --transfer-application "$TRANSFER_APPLICATION" \
  --values "$P_VALUES" \
  --output "data/bcc_dilution_E${E}_production.h5" \
  --checkpoint-dir "data/checkpoints/bcc_dilution_E${E}_production"

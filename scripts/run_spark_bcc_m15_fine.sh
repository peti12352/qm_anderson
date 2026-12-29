#!/bin/bash
# Spark BCC E=4.13 M=15 fine-grid production around the measured M9-M15
# crossing.  The broad p=0.45..0.55 scan and extension pilots remain preserved.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PY:-/home/grego/LLM_chaos_lab/spark_venv/bin/LLM_chaos}"
export PY
E=4.13 M_LIST=15 \
P_VALUES=0.67,0.68,0.69,0.70,0.71,0.72,0.73,0.74,0.75,0.76 \
L=20000 N=200 BATCH_SIZE="${BATCH_SIZE:-10}" KEY_MODE="${KEY_MODE:-legacy}" MATCHED_MAX_WIDTH="${MATCHED_MAX_WIDTH:-32}" \
TRANSFER_APPLICATION="${TRANSFER_APPLICATION:-dense}" \
  bash scripts/run_bcc_dilution_production.sh

#!/bin/bash
# Queue the BCC E=4.13 fine-grid production after the active SC M=14 process.
# The old wrapper is stopped first so its superseded p=0.45..0.55 queue cannot
# start.  Checkpoint reuse makes an M=14 restart safe if it is ever needed.
set -euo pipefail
WAIT_PID="${1:?usage: run_x11_post_m14_bcc.sh ACTIVE_M14_PID}"
cd "$(dirname "$0")/.."
echo "Waiting for M=14 PID ${WAIT_PID} before BCC fine-grid production"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
echo "M=14 process finished; starting BCC E=4.13 M=9,11,13 fine grid"
E=4.13 M_LIST=9,11,13 \
P_VALUES=0.67,0.68,0.69,0.70,0.71,0.72,0.73,0.74,0.75,0.76 \
N=500 KEY_MODE="${KEY_MODE:-legacy}" MATCHED_MAX_WIDTH="${MATCHED_MAX_WIDTH:-32}" \
TRANSFER_APPLICATION="${TRANSFER_APPLICATION:-dense}" \
  bash scripts/run_bcc_dilution_production.sh

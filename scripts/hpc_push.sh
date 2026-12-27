#!/bin/bash
# Push code to an HPC host configured with SSH keys.
# Usage: HPC_DEST=user@host:~/path ./scripts/hpc_push.sh
set -euo pipefail
: "${HPC_DEST:?Set HPC_DEST to user@host:~/path}"
rsync -avz -e "ssh" \
    --exclude 'data/' \
    --exclude '.pixi/' \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '*.pdf' \
    --exclude '.DS_Store' \
    ./ "$HPC_DEST/"

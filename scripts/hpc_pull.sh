#!/bin/bash
# Pull data from an HPC host configured with SSH keys.
# Usage: HPC_SRC=user@host:~/path/data ./scripts/hpc_pull.sh
set -euo pipefail
: "${HPC_SRC:?Set HPC_SRC to user@host:~/path/data}"
rsync -avz -e "ssh" "$HPC_SRC/" ./data/

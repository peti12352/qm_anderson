#!/bin/bash
# Wait for a PID to exit, then run a command.  Useful for keeping a GPU busy
# without starting a timing benchmark concurrently with another job.
set -euo pipefail
PID="${1:?usage: run_after_pid.sh PID command [args...]}"
shift
while kill -0 "$PID" 2>/dev/null; do
    sleep 30
done
exec "$@"

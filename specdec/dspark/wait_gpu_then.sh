#!/usr/bin/env bash
set -euo pipefail

# Wait until a GPU has enough free memory, then run a command (the GPU is shared).
#
#   GPU=1 MIN_FREE_MIB=20480 bash specdec/dspark/wait_gpu_then.sh \
#     env TASK=yakkan GPU=1 bash specdec/dspark/run_dspark.sh train --epochs 3
#
# Free memory must reach MIN_FREE_MIB on STABLE_CHECKS consecutive polls, POLL_SEC
# apart, so a short gap between someone else's jobs does not start the run.
# Wrap it in tmux; it keeps WSL alive while it waits.
GPU="${GPU:?GPU index required}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20480}"
POLL_SEC="${POLL_SEC:-60}"
STABLE_CHECKS="${STABLE_CHECKS:-3}"
[[ $# -gt 0 ]] || { echo "usage: GPU=<i> [MIN_FREE_MIB=...] wait_gpu_then.sh <command...>" >&2; exit 2; }

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
source "$PROJECT_ROOT/envs/wsl_keepalive.sh"
start_wsl_keepalive "$$" || true

echo "$(date -Is) waiting for GPU $GPU free >= ${MIN_FREE_MIB} MiB (${STABLE_CHECKS} polls, every ${POLL_SEC}s)"
ok=0 last_report=0
while (( ok < STABLE_CHECKS )); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
  if [[ "$free" =~ ^[0-9]+$ ]] && (( free >= MIN_FREE_MIB )); then ok=$((ok + 1)); else ok=0; fi
  now=$(date +%s)
  if (( ok > 0 || now - last_report >= 1800 )); then
    echo "$(date -Is) GPU $GPU free=${free} MiB ok=${ok}/${STABLE_CHECKS}"
    last_report=$now
  fi
  (( ok < STABLE_CHECKS )) && sleep "$POLL_SEC"
done
echo "$(date -Is) starting: $*"
exec "$@"

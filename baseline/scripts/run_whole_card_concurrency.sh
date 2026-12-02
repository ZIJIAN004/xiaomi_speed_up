#!/usr/bin/env bash
set -u
# Concurrency sweep of the whole_card evaluation: for each client concurrency in CONCURRENCY (default 4 8 16 32)
# run WA (plain), WB (DSpark k=15) and WG (DSpark + GDN static capture patch, max_num_seqs = concurrency) once each,
# through run_whole_card_serial.sh (full pipeline, same settings otherwise). Output: $SWEEP_ROOT/c<N>/<run>.
#
# Usage (inside WSL, in tmux):
#   DRAFT_PATH=$PWD/runs/dspark/dspark_whole_card_small_e3/best_vllm_trainlayers \
#     bash baseline/scripts/run_whole_card_concurrency.sh
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONCURRENCY="${CONCURRENCY:-4 8 16 32}"
SWEEP_RUNS="${SWEEP_RUNS:-WA WB WG}"
SWEEP_ROOT="${SWEEP_ROOT:-$PROJECT_ROOT/runs/minicpm_whole_card_concurrency_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$SWEEP_ROOT"
# Hold WSL for the whole sweep: each serial run's keep-alive ends with that run, and WSL powers off in the gap
# before the next run starts its own (this killed the 2026-12-01 sweep right after concurrency 4).
source "$PROJECT_ROOT/envs/wsl_keepalive.sh"
echo "[$(date -Is)] $(start_wsl_keepalive "$$" 2>&1 < /dev/null)"
overall=0
for c in $CONCURRENCY; do
  echo "[$(date -Is)] concurrency $c start: runs [$SWEEP_RUNS]"
  WORKERS="$c" RUNS="$SWEEP_RUNS" RUN_ROOT="$SWEEP_ROOT/c$c" bash "$PROJECT_ROOT/baseline/scripts/run_whole_card_serial.sh"
  status=$?
  echo "[$(date -Is)] concurrency $c end status $status"
  (( status == 0 )) || overall=1
done
echo "ALL_DONE $SWEEP_ROOT status $overall"
exit "$overall"

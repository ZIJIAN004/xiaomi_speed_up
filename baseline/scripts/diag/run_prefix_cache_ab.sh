#!/usr/bin/env bash
# Prefix caching on vs off, alternating, ROUNDS rounds (default 3). Run inside tmux.
# Output: $OUT/{on,off}_<i>/info.json + trace.jsonl, $OUT/<name>.log
set -u
source "$(dirname "${BASH_SOURCE[0]}")/diag_common.sh"
OUT=${OUT:-$R/runs/diag_$(date +%Y%m%d_%H%M%S)_prefix_cache_ab}
mkdir -p "$OUT"
source "$R/envs/wsl_keepalive.sh"
start_wsl_keepalive "$$" < /dev/null
cd "$R"
for i in $(seq 1 "${ROUNDS:-3}"); do
  diag_run "$OUT/on_$i" "$WORKERS" '{}'
  diag_run "$OUT/off_$i" "$WORKERS" '{"enable_prefix_caching": false}'
done
echo ALL_DONE

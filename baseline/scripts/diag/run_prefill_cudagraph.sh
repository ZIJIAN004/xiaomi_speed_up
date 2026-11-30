#!/usr/bin/env bash
# Prefill CUDA graph settings of stock vLLM. VARIANTS picks from:
#   base      defaults, 8 workers           p2048     max_prefill_cudagraph_capture_tokens=2048
#   full      cudagraph_mode=FULL (+p2048; vLLM downgrades it to FULL_AND_PIECEWISE for GDN)
#   base_w1   defaults, 1 worker            p2048_w1  p2048, 1 worker
# Output: $OUT/<variant>/info.json + trace.jsonl, $OUT/<variant>.log
set -u
source "$(dirname "${BASH_SOURCE[0]}")/diag_common.sh"
OUT=${OUT:-$R/runs/diag_$(date +%Y%m%d_%H%M%S)_prefill_cudagraph}
mkdir -p "$OUT"
source "$R/envs/wsl_keepalive.sh"
start_wsl_keepalive "$$" < /dev/null
cd "$R"
M='"cudagraph_metrics": true'
P='"max_prefill_cudagraph_capture_tokens": 2048'
for v in ${VARIANTS:-base p2048 full}; do
  case $v in
    base)     diag_run "$OUT/$v" "$WORKERS" "{$M}" ;;
    p2048)    diag_run "$OUT/$v" "$WORKERS" "{$M, \"compilation_config\": {$P}}" ;;
    full)     diag_run "$OUT/$v" "$WORKERS" "{$M, \"compilation_config\": {\"cudagraph_mode\": \"FULL\", $P}}" ;;
    base_w1)  diag_run "$OUT/$v" 1 "{$M}" ;;
    p2048_w1) diag_run "$OUT/$v" 1 "{$M, \"compilation_config\": {$P}}" ;;
    *) echo "unknown variant $v" ;;
  esac
done
echo ALL_DONE

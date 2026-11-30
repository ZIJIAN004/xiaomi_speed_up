#!/usr/bin/env bash
# GDN static capture patch vs stock vLLM, prefix caching off. Run inside tmux.
# ARMS (default "stock1 brk1 gdn1 stock2 brk2 gdn2"), by prefix:
#   stock  stock vLLM
#   brk    stock vLLM + VLLM_USE_BREAKABLE_CUDAGRAPH=1 (also turns torch.compile off; isolates that effect)
#   gdn    VLLM_GDN_STATIC_CAPTURE=1 (this patch; implies breakable)
# All arms: enable_prefix_caching=False, max_num_seqs=8, max_prefill_cudagraph_capture_tokens=2048.
# Check each gdn arm's summary line: overlay_pids >= 2 (driver + EngineCore) and gdn_captures > 0.
# Output: $OUT/<arm>/info.json + trace.jsonl, $OUT/<arm>.log
set -u
source "$(dirname "${BASH_SOURCE[0]}")/../../baseline/scripts/diag/diag_common.sh"
OUT=${OUT:-$R/runs/diag_$(date +%Y%m%d_%H%M%S)_gdn_static_capture}
OV=${OV:-'{"enable_prefix_caching": false, "max_num_seqs": 8, "compilation_config": {"max_prefill_cudagraph_capture_tokens": 2048}}'}
mkdir -p "$OUT"
source "$R/envs/wsl_keepalive.sh"
start_wsl_keepalive "$$" < /dev/null
cd "$R"
for a in ${ARMS:-stock1 brk1 gdn1 stock2 brk2 gdn2}; do
  case $a in
    stock*) diag_run "$OUT/$a" "$WORKERS" "$OV" ;;
    brk*)   diag_run "$OUT/$a" "$WORKERS" "$OV" VLLM_USE_BREAKABLE_CUDAGRAPH=1 ;;
    gdn*)   diag_run "$OUT/$a" "$WORKERS" "$OV" VLLM_GDN_STATIC_CAPTURE=1 ;;
    *) echo "unknown arm $a" ;;
  esac
done
echo ALL_DONE

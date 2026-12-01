#!/usr/bin/env bash
set -u

# Fine-tuned MiniCPM-OCR (whole-card LoRA, merged) on the whole_card IDSpace validation set, same engine,
# concurrency and instrumentation as IA/IB of run_minicpm_omnidocbench.sh (offline AsyncLLM, CUDA graphs on,
# workers=$WORKERS (default 8), warmup 5, 50 profiled representatives, gpu_memory_utilization 0.90, max_model_len 16384, all
# outputs kept), with the LoRA's training input (evaluate_vllm.py --task whole_card: 16-field prompt,
# <=262144 px, max_slice_nums=1):
#   WA) plain decoding      WB) DSpark with $DRAFT_PATH (default: the small-vocab draft, best epoch), k=15
#   WG) WB + the GDN static CUDA graph patch (vllm_patches/gdn_static_capture; implies breakable CUDA graph, i.e.
#       torch.compile off) with the engine settings it requires: $GDN_ENGINE_OVERRIDES
# Runs serially on one GPU; before EACH run it waits until the GPU has more than FREE_THRESHOLD_MIB free, so it
# can be started while that GPU still trains the draft. A failure in one run is recorded and does not stop the rest.
#
# Usage (inside WSL, in tmux):  bash baseline/scripts/run_whole_card_serial.sh      (RUNS="WA WB" by default)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/mr_jiang/speed_up/model/MiniCPM-OCR-1.0-LoRA-whole-card_20261126_001627_295140/merged}"
DRAFT_PATH="${DRAFT_PATH:-$PROJECT_ROOT/runs/dspark/dspark_whole_card_small_e3/best}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-15}"  # = draft block_size
MINICPM_PYTHON="${MINICPM_PYTHON:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}"
DATA_DIR="${DATA_DIR:-/home/mr_jiang/Lora/datasets/IDSpace/whole_card}"
IDSPACE_JSONL="${IDSPACE_JSONL:-$DATA_DIR/validation.jsonl}"
GPU_ID="${GPU_ID:-1}"
FREE_THRESHOLD_MIB="${FREE_THRESHOLD_MIB:-22528}"  # 22 GiB
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
RUNS="${RUNS:-WA WB}"
WORKERS="${WORKERS:-8}"  # client concurrency (in-flight requests), every run
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "WORKERS must be a positive integer" >&2; exit 2; }
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs/minicpm_whole_card_serial_$(date +%Y%m%d_%H%M%S)}"
# WG: the patch launches the in-graph GDN over max_num_seqs rows, so it follows the client concurrency.
DEFAULT_GDN_OVERRIDES='{"enable_prefix_caching": false, "max_num_seqs": '"$WORKERS"', "compilation_config": {"max_prefill_cudagraph_capture_tokens": 2048}}'
GDN_ENGINE_OVERRIDES="${GDN_ENGINE_OVERRIDES:-$DEFAULT_GDN_OVERRIDES}"
SPEC_CONFIG="{\"method\":\"dspark\",\"model\":\"$DRAFT_PATH\",\"num_speculative_tokens\":$NUM_SPECULATIVE_TOKENS}"
LOG_ROOT="$RUN_ROOT/logs"
[[ ! -e "$RUN_ROOT/status.json" ]] || { echo "Run root already used: $RUN_ROOT" >&2; exit 2; }
[[ "$GPU_ID" != 0 || "${ALLOW_GPU0:-0}" == 1 ]] || { echo "refusing GPU 0 (host rule: <=15GB jobs only)" >&2; exit 2; }
mkdir -p "$LOG_ROOT"

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$LOG_ROOT/orchestrator.log"; }

source "$PROJECT_ROOT/envs/wsl_keepalive.sh"
log "$(start_wsl_keepalive "$$" 2>&1 < /dev/null)"  # powershell.exe would swallow a piped script's stdin

failed=0
check() { if [[ "$1" == ok ]]; then log "found: $2"; else log "MISSING: $2"; failed=1; fi; }
[[ -f "$MODEL_PATH/config.json" && -f "$MODEL_PATH/model.safetensors" ]] && r=ok || r=no; check "$r" "model $MODEL_PATH"
[[ -x "$MINICPM_PYTHON" ]] && r=ok || r=no; check "$r" "inference python $MINICPM_PYTHON"
[[ -f "$IDSPACE_JSONL" ]] && r=ok || r=no; check "$r" "whole_card data $IDSPACE_JSONL"
if (( failed )); then log "Validation failed; nothing started"; exit 2; fi
log "Plan: runs [$RUNS] on GPU $GPU_ID, client concurrency $WORKERS; model $MODEL_PATH; WB/WG speculative_config=$SPEC_CONFIG; WG engine overrides=$GDN_ENGINE_OVERRIDES"

wait_for_gpu() {
  log "Waiting for GPU $GPU_ID free memory > ${FREE_THRESHOLD_MIB} MiB (check every ${INTERVAL_SECONDS}s)"
  while :; do
    free_mib="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]' | head -n 1)"
    if [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib > FREE_THRESHOLD_MIB )); then
      log "GPU $GPU_ID free memory ${free_mib} MiB; starting"
      return
    fi
    sleep "$INTERVAL_SECONDS"
  done
}

run_whole_card() {  # run_whole_card <name> <speculative config or empty> [gdn]
  local name="$1" spec="$2" gdn="${3:-}" status=0
  wait_for_gpu
  if [[ -n "$spec" ]]; then
    # The draft is checked only now: it may still be training when this script starts.
    if [[ ! -f "$DRAFT_PATH/config.json" || ! -f "$DRAFT_PATH/model.safetensors" ]]; then
      log "MISSING: DSpark draft $DRAFT_PATH; skipping $name"; return 2
    fi
    log "draft $DRAFT_PATH: $(cat "$DRAFT_PATH/dspark_train_info.json" 2>/dev/null | tr -d '\n' | cut -c1-300)"
  fi
  log "Starting run $name -> $RUN_ROOT/$name"
  (
    cd "$PROJECT_ROOT" || exit 1
    spec_args=()
    [[ -n "$spec" ]] && spec_args=(--speculative-config "$spec")
    pypath="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -n "$gdn" ]]; then
      # The overlay must load in the driver too (it builds the engine config), so its bootstrap goes on PYTHONPATH here.
      export VLLM_GDN_STATIC_CAPTURE=1
      pypath="$PROJECT_ROOT/baseline/harness/server_bootstrap:$pypath"
      spec_args+=(--engine-overrides "$GDN_ENGINE_OVERRIDES")
    fi
    PYTHONPATH="$pypath" "$MINICPM_PYTHON" baseline/idspace/scripts/evaluate_vllm.py \
      --task whole_card --input-jsonl "$IDSPACE_JSONL" --image-root "$DATA_DIR" \
      --model "$MODEL_PATH" --output "$RUN_ROOT/$name" --split validation \
      --workers "$WORKERS" --gpu "$GPU_ID" --warmup "${IDSPACE_WARMUP:-5}" \
      --representatives "${IDSPACE_REPRESENTATIVES:-50}" --output-retention all "${spec_args[@]}"
  ) >"$LOG_ROOT/$name.log" 2>&1 || status=$?
  if [[ -n "$gdn" ]]; then  # the patch reports itself; without these lines the run silently used stock vLLM
    log "$name: overlay enabled in $(grep -c 'gdn_static_capture\] enabled' "$LOG_ROOT/$name.log") processes," \
        "$(grep -c 'capturing static GDN core' "$LOG_ROOT/$name.log") GDN graph captures"
  fi
  log "Run $name finished with status $status"
  return "$status"
}

declare -A status=()
for run in $RUNS; do
  case "$run" in
    WA) run_whole_card WA_whole_card_plain "" && status[WA_whole_card_plain]=0 || status[WA_whole_card_plain]=$? ;;
    WB) name=WB_whole_card_dspark_k${NUM_SPECULATIVE_TOKENS}
        run_whole_card "$name" "$SPEC_CONFIG" && status[$name]=0 || status[$name]=$? ;;
    WG) name=WG_whole_card_dspark_k${NUM_SPECULATIVE_TOKENS}_gdn
        run_whole_card "$name" "$SPEC_CONFIG" gdn && status[$name]=0 || status[$name]=$? ;;
    *) log "Unknown run '$run' (use WA, WB, WG)"; status[$run]=2 ;;
  esac
done

overall=0
json="{\"gpu\":$GPU_ID,\"workers\":$WORKERS,\"free_threshold_mib\":$FREE_THRESHOLD_MIB,\"model\":\"$MODEL_PATH\",\"draft\":\"$DRAFT_PATH\",\"runs\":{"
sep=""
for name in "${!status[@]}"; do
  json+="$sep\"$name\":${status[$name]}"; sep=","
  (( status[$name] == 0 )) || overall=1
done
printf '%s}}\n' "$json" | tee "$RUN_ROOT/status.json"
exit "$overall"

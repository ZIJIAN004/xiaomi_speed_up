#!/usr/bin/env bash
set -u

# Yakkan-Calc held-out pages (367 PP-DocLayoutV3 pages, 8479 blocks) through the official page pipeline with the
# merged Yakkan LoRA served by vLLM (baseline/yakkan/evaluate_yakkan_vllm.py: per-label prompts and caps, slices 9,
# content-block strip fallback, Markdown assembly, region-aligned CER), same engine settings as the whole_card runs
# (offline AsyncLLM, CUDA graphs on, gpu_memory_utilization 0.90, max_model_len 16384, $WORKERS in-flight requests):
#   YA) plain decoding      YB) DSpark with $DRAFT_PATH (tail-padded Yakkan draft, best epoch), k=15
#   YG) YB + the GDN static CUDA graph patch (vllm_patches/gdn_static_capture; breakable CUDA graph) with the
#       engine settings it requires: $GDN_ENGINE_OVERRIDES
# Runs serially on one GPU; before EACH run it waits until the GPU has more than FREE_THRESHOLD_MIB free. A failure
# in one run is recorded and does not stop the rest.
#
# Usage (inside WSL, in tmux):  bash baseline/yakkan/run_yakkan_serial.sh        (RUNS="YA YB YG" by default)
#   smoke:  MAX_PAGES=6 WARMUP_PAGES=1 RUNS="YB" bash baseline/yakkan/run_yakkan_serial.sh
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/home/mr_jiang/speed_up/model/MiniCPM-OCR-1.0-Yakkan-Calc-Official-LoRA-step5196/merged}"
DRAFT_PATH="${DRAFT_PATH:-$PROJECT_ROOT/runs/dspark/dspark_yakkan_tailpad_e3/best}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-15}"  # = draft block_size
MINICPM_PYTHON="${MINICPM_PYTHON:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}"
DATA_DIR="${DATA_DIR:-/home/mr_jiang/speed_up/jp_ocr/pdf_validation_layout}"
OFFICIAL_CODE="${OFFICIAL_CODE:-/home/mr_jiang/speed_up/jp_ocr/code}"
GPU_ID="${GPU_ID:-1}"
FREE_THRESHOLD_MIB="${FREE_THRESHOLD_MIB:-22528}"  # 22 GiB
INTERVAL_SECONDS="${INTERVAL_SECONDS:-60}"
RUNS="${RUNS:-YA YB YG}"
WORKERS="${WORKERS:-8}"            # in-flight vLLM requests, every run
WARMUP_PAGES="${WARMUP_PAGES:-3}"
MAX_PAGES="${MAX_PAGES:-0}"        # >0: smoke test on the first N pages
[[ "$WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "WORKERS must be a positive integer" >&2; exit 2; }
RUN_ROOT="${RUN_ROOT:-$PROJECT_ROOT/runs/yakkan_serial_$(date +%Y%m%d_%H%M%S)}"
# YG: the patch launches the in-graph GDN over max_num_seqs rows, so it follows the client concurrency.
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
[[ -f "$MODEL_PATH/config.json" && ( -f "$MODEL_PATH/model.safetensors" || -f "$MODEL_PATH/model.safetensors.index.json" ) ]] \
  && r=ok || r=no; check "$r" "model $MODEL_PATH"
[[ -x "$MINICPM_PYTHON" ]] && r=ok || r=no; check "$r" "inference python $MINICPM_PYTHON"
[[ -s "$DATA_DIR/test.jsonl" && -s "$DATA_DIR/prepare.completed.json" && -d "$DATA_DIR/crops" ]] && r=ok || r=no
check "$r" "PP-V3 page data $DATA_DIR"
[[ -f "$OFFICIAL_CODE/validation/evaluate_yakkan_official.py" && -d "$OFFICIAL_CODE/sdk/minicpmvocr" ]] && r=ok || r=no
check "$r" "official evaluator + SDK $OFFICIAL_CODE"
if (( failed )); then log "Validation failed; nothing started"; exit 2; fi
log "Plan: runs [$RUNS] on GPU $GPU_ID, $WORKERS in-flight requests, warmup $WARMUP_PAGES pages, max_pages $MAX_PAGES;" \
    "model $MODEL_PATH; YB/YG speculative_config=$SPEC_CONFIG; YG engine overrides=$GDN_ENGINE_OVERRIDES"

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

run_yakkan() {  # run_yakkan <name> <speculative config or empty> [gdn]
  local name="$1" spec="$2" gdn="${3:-}" status=0
  wait_for_gpu
  if [[ -n "$spec" ]]; then
    if [[ ! -f "$DRAFT_PATH/config.json" || ! -f "$DRAFT_PATH/model.safetensors" ]]; then
      log "MISSING: DSpark draft $DRAFT_PATH; skipping $name"; return 2
    fi
    # Training reads aux features after layers 3/7/11/15/19; without this key vLLM takes 4/8/12/16/20.
    grep -q eagle_aux_hidden_state_layer_ids "$DRAFT_PATH/config.json" \
      || { log "draft config lacks eagle_aux_hidden_state_layer_ids; skipping $name"; return 2; }
    log "draft $DRAFT_PATH: $(cat "$DRAFT_PATH/dspark_train_info.json" 2>/dev/null | tr -d '\n' | cut -c1-300)"
  fi
  log "Starting run $name -> $RUN_ROOT/$name"
  (
    cd "$PROJECT_ROOT" || exit 1
    extra=()
    [[ -n "$spec" ]] && extra=(--speculative-config "$spec")
    pypath="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
    if [[ -n "$gdn" ]]; then
      # The overlay must load in the driver too (it builds the engine config), so its bootstrap goes on PYTHONPATH here.
      export VLLM_GDN_STATIC_CAPTURE=1
      pypath="$PROJECT_ROOT/baseline/harness/server_bootstrap:$pypath"
      extra+=(--engine-overrides "$GDN_ENGINE_OVERRIDES")
    fi
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
    PYTHONPATH="$pypath" "$MINICPM_PYTHON" -u baseline/yakkan/evaluate_yakkan_vllm.py \
      --model "$MODEL_PATH" --data "$DATA_DIR" --official-code "$OFFICIAL_CODE" --output "$RUN_ROOT/$name" \
      --gpu "$GPU_ID" --workers "$WORKERS" --warmup-pages "$WARMUP_PAGES" --max-pages "$MAX_PAGES" "${extra[@]}"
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
    YA) run_yakkan YA_yakkan_plain "" && status[YA_yakkan_plain]=0 || status[YA_yakkan_plain]=$? ;;
    YB) name=YB_yakkan_dspark_k${NUM_SPECULATIVE_TOKENS}
        run_yakkan "$name" "$SPEC_CONFIG" && status[$name]=0 || status[$name]=$? ;;
    YG) name=YG_yakkan_dspark_k${NUM_SPECULATIVE_TOKENS}_gdn
        run_yakkan "$name" "$SPEC_CONFIG" gdn && status[$name]=0 || status[$name]=$? ;;
    *) log "Unknown run '$run' (use YA, YB, YG)"; status[$run]=2 ;;
  esac
done

overall=0
json="{\"gpu\":$GPU_ID,\"workers\":$WORKERS,\"max_pages\":$MAX_PAGES,\"model\":\"$MODEL_PATH\",\"draft\":\"$DRAFT_PATH\",\"runs\":{"
sep=""
for name in "${!status[@]}"; do
  json+="$sep\"$name\":${status[$name]}"; sep=","
  (( status[$name] == 0 )) || overall=1
done
printf '%s}}\n' "$json" | tee "$RUN_ROOT/status.json"
exit "$overall"

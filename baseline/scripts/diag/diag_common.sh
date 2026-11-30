#!/usr/bin/env bash
# Shared settings of the diagnostic launchers (source it). Every value can be overridden from the environment.
# Defaults: whole_card task, LoRA-merged MiniCPM-OCR, DSpark trainlayers draft (k=15), GPU 1, 8 workers.
DIAG_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
R=${R:-$DIAG_REPO}
PY=${PY:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}
MAN=${MAN:-$R/runs/minicpm_whole_card_trainlayers_20261130_114101/WB_whole_card_dspark_k15/idspace_manifest.jsonl}
MODEL=${MODEL:-/home/mr_jiang/speed_up/model/MiniCPM-OCR-1.0-LoRA-whole-card_20261126_001627_295140/merged}
SPEC=${SPEC:-'{"method":"dspark","model":"'$R'/runs/dspark/dspark_whole_card_small_e3/best_vllm_trainlayers","num_speculative_tokens":15}'}
GPU=${GPU:-1}
WORKERS=${WORKERS:-8}
N=${N:-500}
BOOT=$R/baseline/harness/server_bootstrap
TRACE=$R/baseline/scripts/diag/diag_spec_trace.py

# diag_run <out_dir> <workers> <overrides_json> [VAR=value ...]: one engine run; prints a one-line summary.
diag_run() {
  local out=$1 workers=$2 overrides=$3; shift 3
  echo "[$(date -Is)] start $(basename "$out")"
  env "$@" DIAG_ENGINE_OVERRIDES="$overrides" PYTHONPATH="$BOOT:$R" \
    "$PY" "$TRACE" "$R" "$MAN" "$out" "$MODEL" "$SPEC" "$workers" "$N" "$GPU" > "$out.log" 2>&1
  local status=$?
  echo "[$(date -Is)] end $(basename "$out") status $status" \
    "overlay_pids=$(grep -c 'gdn_static_capture\] enabled' "$out.log")" \
    "gdn_captures=$(grep -c 'capturing static GDN core' "$out.log")" \
    "$(grep DIAG_DONE "$out.log")"
}

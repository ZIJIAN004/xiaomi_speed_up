#!/usr/bin/env bash
set -euo pipefail

# Block-routed draft vocabulary: the first experiment (whole_card, 1920-token task vocabulary, K=8 + shared 128).
#
#   bash specdec/insight/run_route_experiment.sh            # inside WSL, in tmux; GPU 0 by default
#
# All drafts start from the same random init (--random-init --seed $SEED) on the small-vocab draft and
# share epoch 1 (e1). Then, from e1's trainer state (same optimizer, LR schedule and data order):
#   e1      full 1920 vocab, epoch 1 of a 2-epoch schedule                 (shared start)
#   router  e1 draft frozen, router only, 1 epoch                          (5: routing without draft change)
#   full2   full vocab, epoch 2                                            (2: compute-matched baseline)
#   joint   draft + router, epoch 2, router from `router`                  (6: the method)
#   static  fixed top-N frequency shortlist, epoch 2, N = router's mean shortlist (3: static control)
#   evals   oracle routing on full2 and joint (7: upper bound); router threshold sweep on joint
# Stages run in pairs on one GPU (router+full2, joint+static); each pair waits for free memory.
# Every stage writes DONE when it finishes; a rerun skips finished stages (e.g. after a host reboot).
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY="${PY:-/home/mr_jiang/miniforge3/envs/minicpm_ocr/bin/python}"
MODEL="${MODEL:-/home/mr_jiang/speed_up/model/MiniCPM-OCR-1.0-LoRA-whole-card_20261126_001627_295140/merged}"
DATA_DIR="${DATA_DIR:-/home/mr_jiang/Lora/datasets/IDSpace/whole_card}"
SMALL_DRAFT="${SMALL_DRAFT:-$PROJECT_ROOT/runs/dspark/whole_card_small_vocab_draft}"
ROUTE_GROUPS="${ROUTE_GROUPS:-$PROJECT_ROOT/runs/vocab_route/whole_card_small_K8/A_K8_S128.pt}"
SEED="${SEED:-42}"
GPU="${GPU:-0}"
PAIR_FREE_MIB="${PAIR_FREE_MIB:-15000}"   # two runs of ~6.6 GB each
THRESHOLDS="${THRESHOLDS:-0.2 0.3 0.5 0.7 0.9}"
TRACKER="${TRACKER:-swanlab}"
OUT="${OUT:-$PROJECT_ROOT/runs/vocab_route/exp_K8_S128_seed$SEED}"

for path in "$MODEL" "$SMALL_DRAFT"; do [[ -d "$path" ]] || { echo "missing $path" >&2; exit 2; }; done
for path in "$ROUTE_GROUPS" "$DATA_DIR/train.jsonl" "$DATA_DIR/validation.jsonl"; do
  [[ -f "$path" ]] || { echo "missing $path" >&2; exit 2; }
done
if [[ "$TRACKER" == swanlab && -z "${SWANLAB_API_KEY:-}" && -f "$HOME/.swanlab_key" ]]; then
  SWANLAB_API_KEY="$(tr -d '[:space:]' < "$HOME/.swanlab_key")"; export SWANLAB_API_KEY
fi
export CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1
mkdir -p "$OUT"
cd "$PROJECT_ROOT"
log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$OUT/orchestrator.log"; }
source "$PROJECT_ROOT/envs/wsl_keepalive.sh"
log "$(start_wsl_keepalive "$$" 2>&1 || true)"
log "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown); out=$OUT gpu=$GPU seed=$SEED groups=$ROUTE_GROUPS"

N_TRAIN=$(grep -c . "$DATA_DIR/train.jsonl")
EPOCH_STEPS=$(( (N_TRAIN + 15) / 16 ))   # --grad-accum 16 (default)
COMMON=(--model "$MODEL" --train-jsonl "$DATA_DIR/train.jsonl" --image-root "$DATA_DIR"
        --val-jsonl "$DATA_DIR/validation.jsonl" --task whole_card --seed "$SEED" --tracker "$TRACKER")
FROM_INIT=(--init-draft "$SMALL_DRAFT" --random-init)

wait_gpu() {   # wait_gpu <free MiB>
  while :; do
    free=$(nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')
    if [[ "$free" =~ ^[0-9]+$ ]] && (( free > $1 )); then return; fi
    log "GPU $GPU free ${free} MiB <= $1; waiting"
    sleep 120
  done
}

stage() {   # stage <name> <args...>: train_dspark into $OUT/<name>, skipped when DONE exists
  local name="$1"; shift
  local dir="$OUT/$name"
  if [[ -f "$dir/DONE" ]]; then log "skip $name (DONE)"; return 0; fi
  mkdir -p "$dir"
  log "start $name"
  if "$PY" specdec/dspark/train_dspark.py "${COMMON[@]}" --output-dir "$dir" --tracker-run-name "route_$name" "$@" \
      > "$dir/train.log" 2>&1; then
    touch "$dir/DONE"; log "done $name"
  else
    log "FAILED $name (see $dir/train.log)"; return 1
  fi
}

evaluate() {   # evaluate <name> <args...>: --eval-only into $OUT/evals/<name>
  local name="$1"; shift
  local dir="$OUT/evals/$name"
  if [[ -f "$dir/DONE" ]]; then log "skip eval $name (DONE)"; return 0; fi
  mkdir -p "$dir"
  if "$PY" specdec/dspark/train_dspark.py "${COMMON[@]}" --tracker none --output-dir "$dir" --eval-only "$@" \
      > "$dir/eval.log" 2>&1; then
    touch "$dir/DONE"; log "done eval $name: $(grep -o 'val/eal=[0-9.]*' "$dir/eval.log" | tail -1)"
  else
    log "FAILED eval $name (see $dir/eval.log)"; return 1
  fi
}

# 1. shared epoch 1 (full 1920 vocab) of a 2-epoch schedule
wait_gpu 8000
stage e1 "${FROM_INIT[@]}" --epochs 2 --stop-after-steps "$EPOCH_STEPS"
E1_STATE="$OUT/e1/last/trainer_state.pt"

# 2. router on the frozen e1 draft  ||  full-vocab epoch 2
wait_gpu "$PAIR_FREE_MIB"
stage router --init-draft "$OUT/e1/last" --route-mode router --route-groups "$ROUTE_GROUPS" --epochs 1 &
pid_a=$!
sleep 300   # stagger the two target loads / compiles
stage full2 "${FROM_INIT[@]}" --epochs 2 --resume "$E1_STATE" &
pid_b=$!
wait "$pid_a"; wait "$pid_b"

# static N = the router's mean validation shortlist (shared + selected groups) on the e1 draft
STATIC_N=$("$PY" - "$OUT/router/history.json" <<'PY'
import json, sys
history = [h for h in json.load(open(sys.argv[1])) if h.get("epoch", -1) >= 0]
print(round(history[-1]["val/route_shortlist_frac"] * 1920))
PY
)
log "static shortlist size N=$STATIC_N (router's mean validation shortlist)"

# 3. joint (draft + router)  ||  static control
wait_gpu "$PAIR_FREE_MIB"
stage joint "${FROM_INIT[@]}" --epochs 2 --resume "$E1_STATE" --route-mode joint --route-groups "$ROUTE_GROUPS" \
  --router-init "$OUT/router/last/router.pt" &
pid_a=$!
sleep 300
stage static "${FROM_INIT[@]}" --epochs 2 --resume "$E1_STATE" --route-mode static --route-groups "$ROUTE_GROUPS" \
  --static-size "$STATIC_N" &
pid_b=$!
wait "$pid_a"; wait "$pid_b"

# 4. evaluations of the epoch-2 drafts (last/ = end of epoch 2 for every arm)
wait_gpu 8000
evaluate full2_dense --init-draft "$OUT/full2/last"
evaluate full2_oracle --init-draft "$OUT/full2/last" --route-mode oracle --route-groups "$ROUTE_GROUPS"
evaluate joint_oracle --init-draft "$OUT/joint/last" --route-mode oracle --route-groups "$ROUTE_GROUPS"
evaluate e1_oracle --init-draft "$OUT/e1/last" --route-mode oracle --route-groups "$ROUTE_GROUPS"
for t in $THRESHOLDS; do
  evaluate "joint_t$t" --init-draft "$OUT/joint/last" --route-mode joint --route-groups "$ROUTE_GROUPS" \
    --router-init "$OUT/joint/last/router.pt" --route-threshold "$t"
  evaluate "router_t$t" --init-draft "$OUT/e1/last" --route-mode router --route-groups "$ROUTE_GROUPS" \
    --router-init "$OUT/router/last/router.pt" --route-threshold "$t"
done
log "all stages finished; results under $OUT"

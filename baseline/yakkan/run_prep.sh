#!/usr/bin/env bash
# Yakkan-Calc preprocessing on this host, following the official run (code/validation, 12-01):
#  A. official annotations -> per-page Markdown targets + pages.jsonl   (CPU)
#  B. region SFT crops (train/validation, text + table OTSL)            (CPU)
#  C. PP-DocLayoutV3 on the 367 held-out pages -> SDK region crops      (GPU0)
set -Eeuo pipefail
W=/home/mr_jiang/speed_up/jp_ocr
SRC=/home/mr_jiang/Lora/PDFextract/JP/datasets/yakkan-calc
PY=/home/mr_jiang/Lora/envs/xiaomi_layout/bin/python
LAYOUT_W=/home/mr_jiang/Lora/models/xiaomi_ocr0/PP-DocLayoutV3
export PYTHONPATH="$W/code/validation:$W/code/sdk" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1
cd $W
st(){ printf '{"stage":"%s","time":"%s"}\n' "$1" "$(date -Is)" > status.json; echo "$(date -Is) $1"; }
trap 'st "failed rc=$?"' ERR
if [[ ! -s yakkan-calc-minicpm/completed.json ]]; then
  rm -rf yakkan-calc-minicpm; st A_markdown
  /usr/bin/time -v $PY -u code/validation/prepare_yakkan_markdown.py $SRC yakkan-calc-minicpm > logs/A_markdown.log 2>&1
fi
if [[ ! -s region_sft/completed.json ]]; then
  rm -rf region_sft; st B_region_sft
  /usr/bin/time -v $PY -u code/validation/prepare_yakkan_official.py yakkan-calc-minicpm/pages.jsonl region_sft --workers 8 > logs/B_region_sft.log 2>&1
fi
if [[ ! -s pdf_validation_layout/prepare.completed.json ]]; then
  rm -rf pdf_validation_layout; st C_ppv3_layout_gpu0
  /usr/bin/time -v $PY -u code/validation/prepare_yakkan_official_eval.py region_sft/pages.jsonl yakkan-calc-minicpm $LAYOUT_W pdf_validation_layout > logs/C_layout.log 2>&1
fi
st completed

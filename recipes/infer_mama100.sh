#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-black-forest-labs/FLUX.2-klein-base-9B}"
DATASET_DIR="${DATASET_DIR:-data/processed/mama100/pec}"
METADATA_JSONL="${METADATA_JSONL:-${DATASET_DIR}/val.jsonl}"
LORA_DIR="${LORA_DIR:-weights/challenge/lora}"
PEC_CSV="${PEC_CSV:-outputs/pec_predictor/mama100_predictions.csv}"
OUT_DIR="${OUT_DIR:-outputs/mama100_predictions}"

python scripts/infer_mama.py \
  --dataset-dir "${DATASET_DIR}" \
  --metadata-jsonl "${METADATA_JSONL}" \
  --pretrained-model "${MODEL}" \
  --lora-dir "${LORA_DIR}" \
  --output-dir "${OUT_DIR}" \
  --decode-mode pec_q99p99_pred \
  --pec-predictions-csv "${PEC_CSV}" \
  --prompt "synthetic post-contrast breast DCE-MRI slice, same anatomy, z-score normalized" \
  --num-inference-steps 30 \
  --guidance-scale 3.0 \
  --seed 20260627 \
  --dtype bf16

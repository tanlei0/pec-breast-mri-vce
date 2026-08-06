#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-black-forest-labs/FLUX.2-klein-base-9B}"
CONFIG="${CONFIG:-configs/generator_pec.yaml}"
TRAIN_JSONL="${TRAIN_JSONL:-data/processed/pec_top8/train.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/generator_pec}"
NUM_PROCESSES="${NUM_PROCESSES:-6}"
PER_GPU_BATCH="${PER_GPU_BATCH:-6}"

accelerate launch --num_processes "${NUM_PROCESSES}" scripts/train_generator.py \
  --config "${CONFIG}" \
  --pretrained-model "${MODEL}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --output-dir "${OUT_DIR}" \
  --train-batch-size "${PER_GPU_BATCH}"

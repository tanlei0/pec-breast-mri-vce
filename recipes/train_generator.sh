#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-black-forest-labs/FLUX.2-klein-base-9B}"
TRAIN_JSONL="${TRAIN_JSONL:-data/processed/pec_top8/train.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/generator_pec}"
NUM_PROCESSES="${NUM_PROCESSES:-8}"
PER_GPU_BATCH="${PER_GPU_BATCH:-4}"

accelerate launch --num_processes "${NUM_PROCESSES}" scripts/train_generator.py \
  --pretrained-model "${MODEL}" \
  --train-jsonl "${TRAIN_JSONL}" \
  --output-dir "${OUT_DIR}" \
  --image-size 512 \
  --rank 128 \
  --network-alpha 128 \
  --train-batch-size "${PER_GPU_BATCH}" \
  --num-train-epochs 20 \
  --learning-rate 1e-4 \
  --caption-dropout-prob 0 \
  --roi-loss-lambda 4 \
  --checkpointing-epochs 1 \
  --checkpointing-start-steps 1 \
  --gradient-checkpointing \
  --mixed-precision bf16 \
  --seed 20260522

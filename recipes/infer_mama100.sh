#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${BASE_MODEL:-black-forest-labs/FLUX.2-klein-base-9B}"
HF_REPO="${HF_REPO:-QinLei086/pec-breast-mri-vce}"
ARTIFACT_DIR="${ARTIFACT_DIR:-models/pec-breast-mri-vce}"
SOURCE_JSONL="${SOURCE_JSONL:-data/processed/mama_source/mama100/source.jsonl}"
DATASET_DIR="${DATASET_DIR:-data/processed/mama100/pec}"
PREDICTOR_OUT="${PREDICTOR_OUT:-${DATASET_DIR}/predictor}"
OUT_DIR="${OUT_DIR:-outputs/mama100_predictions}"
DEVICE="${DEVICE:-cuda}"
PYTHON="${PYTHON:-python}"
DOWNLOAD_WEIGHTS="${DOWNLOAD_WEIGHTS:-1}"
PREPARE_ONLY="${PREPARE_ONLY:-0}"

if [[ ! -f "${SOURCE_JSONL}" ]]; then
  echo "Missing ${SOURCE_JSONL}. Reconstruct MAMA100 first; see docs/DATA.md." >&2
  exit 1
fi

required_artifacts=(
  "${ARTIFACT_DIR}/pec/checkpoint_best.pt"
  "${ARTIFACT_DIR}/pec/config.yaml"
  "${ARTIFACT_DIR}/pec/normalization.json"
)
if [[ "${PREPARE_ONLY}" != "1" ]]; then
  required_artifacts+=(
    "${ARTIFACT_DIR}/lora/easycontrol_lora.safetensors"
    "${ARTIFACT_DIR}/prompt/prompt_da_peakpost_bf16.pt"
  )
fi

missing_artifact=0
for path in "${required_artifacts[@]}"; do
  [[ -f "${path}" ]] || missing_artifact=1
done

if [[ "${DOWNLOAD_WEIGHTS}" == "1" && "${missing_artifact}" == "1" ]]; then
  "${PYTHON}" - "${HF_REPO}" "${ARTIFACT_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
PY
fi

for path in "${required_artifacts[@]}"; do
  [[ -f "${path}" ]] || { echo "Missing released artifact: ${path}" >&2; exit 1; }
done

"${PYTHON}" scripts/predict_endpoints.py \
  --config "${ARTIFACT_DIR}/pec/config.yaml" \
  --checkpoint "${ARTIFACT_DIR}/pec/checkpoint_best.pt" \
  --normalization "${ARTIFACT_DIR}/pec/normalization.json" \
  --metadata-jsonl "${SOURCE_JSONL}" \
  --out-dir "${PREDICTOR_OUT}" \
  --device "${DEVICE}" \
  --source-only

"${PYTHON}" scripts/prepare_pec_inference_dataset.py \
  --metadata-jsonl "${SOURCE_JSONL}" \
  --predictions-csv "${PREDICTOR_OUT}/predictions.csv" \
  --out-dir "${DATASET_DIR}" \
  --gamma 2.2 \
  --overwrite

if [[ "${PREPARE_ONLY}" == "1" ]]; then
  echo "Prepared ${DATASET_DIR}/val.jsonl; skipping FLUX.2 loading."
  exit 0
fi

"${PYTHON}" scripts/infer_mama.py \
  --dataset-dir "${DATASET_DIR}" \
  --metadata-jsonl "${DATASET_DIR}/val.jsonl" \
  --pretrained-model "${BASE_MODEL}" \
  --lora-dir "${ARTIFACT_DIR}/lora" \
  --prompt-embedding "${ARTIFACT_DIR}/prompt/prompt_da_peakpost_bf16.pt" \
  --output-dir "${OUT_DIR}" \
  --decode-mode pec_q99p99_pred \
  --num-inference-steps 30 \
  --guidance-scale 3.0 \
  --seed 20260627 \
  --dtype bf16 \
  --device "${DEVICE}"

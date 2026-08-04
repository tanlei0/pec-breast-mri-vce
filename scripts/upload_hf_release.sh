#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO_ID=""
SOURCE_STAGE=""
OUTPUT_DIR=""
VISIBILITY="private"
PREPARE_ONLY=0
ASSUME_YES=0

usage() {
  cat <<'EOF'
Prepare and upload the verified challenge weights to Hugging Face.

Usage:
  bash scripts/upload_hf_release.sh \
    --repo-id <namespace>/pec-breast-mri-vce \
    --source-stage /path/to/final/challenge/model_stage \
    [--output-dir /path/to/empty/staging-dir] \
    [--private | --public] [--prepare-only] [--yes]

The default is a private model repository. No token is accepted on the command
line; authenticate first with `hf auth login`.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-id) REPO_ID="${2:?missing value for --repo-id}"; shift 2 ;;
    --source-stage) SOURCE_STAGE="${2:?missing value for --source-stage}"; shift 2 ;;
    --output-dir) OUTPUT_DIR="${2:?missing value for --output-dir}"; shift 2 ;;
    --private) VISIBILITY="private"; shift ;;
    --public) VISIBILITY="public"; shift ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --yes) ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$REPO_ID" ]] || { echo "--repo-id is required" >&2; exit 2; }
[[ "$REPO_ID" == */* ]] || {
  echo "--repo-id must be <namespace>/<model-name>" >&2
  exit 2
}
[[ -d "$SOURCE_STAGE" ]] || {
  echo "--source-stage is not a directory: $SOURCE_STAGE" >&2
  exit 2
}

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PY="$PYTHON_BIN"
elif command -v python >/dev/null 2>&1; then
  PY=$(command -v python)
elif command -v python3 >/dev/null 2>&1; then
  PY=$(command -v python3)
else
  echo "Python not found. Activate the PEC/FLUX environment first." >&2
  exit 1
fi

if [[ -z "$OUTPUT_DIR" ]]; then
  OUTPUT_DIR=$(mktemp -d "${TMPDIR:-/tmp}/pec-hf-release.XXXXXX")
fi

"$PY" "$ROOT/scripts/prepare_hf_release.py" \
  --source-stage "$SOURCE_STAGE" \
  --output-dir "$OUTPUT_DIR" \
  --repo-id "$REPO_ID"

echo
echo "Release staged at: $OUTPUT_DIR"
echo "Visibility: $VISIBILITY"
echo "FLUX.2 base and FP8 files were excluded."

if [[ "$PREPARE_ONLY" == "1" ]]; then
  echo "Prepare-only mode: nothing was uploaded."
  exit 0
fi

if [[ -n "${HF_BIN:-}" ]]; then
  HF="$HF_BIN"
elif command -v hf >/dev/null 2>&1; then
  HF=$(command -v hf)
elif [[ -x "$(dirname "$PY")/hf" ]]; then
  HF="$(dirname "$PY")/hf"
else
  echo "Hugging Face CLI not found. Install huggingface_hub and run hf auth login." >&2
  exit 1
fi

"$HF" auth whoami

if [[ "$ASSUME_YES" != "1" ]]; then
  read -r -p "Upload this ${VISIBILITY} model release to ${REPO_ID}? [y/N] " answer
  [[ "$answer" =~ ^[Yy]$ ]] || {
    echo "Upload cancelled; staged files were kept at $OUTPUT_DIR"
    exit 0
  }
fi

if [[ "$VISIBILITY" == "private" ]]; then
  VISIBILITY_FLAG="--private"
else
  VISIBILITY_FLAG="--no-private"
fi

"$HF" upload "$REPO_ID" "$OUTPUT_DIR" . \
  --repo-type model \
  "$VISIBILITY_FLAG" \
  --commit-message "Release original MAMA-SYNTH challenge artifacts"

echo "Upload complete: https://huggingface.co/${REPO_ID}"

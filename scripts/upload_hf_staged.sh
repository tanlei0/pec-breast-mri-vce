#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
REPO_ID="${HF_REPO_ID:-QinLei086/pec-breast-mri-vce}"
STAGE_DIR="${HF_STAGE_DIR:-${ROOT}/dist/hf/pec-breast-mri-vce-v1}"

if [[ -n "${HF_BIN:-}" ]]; then
  HF="${HF_BIN}"
elif command -v hf >/dev/null 2>&1; then
  HF=$(command -v hf)
else
  echo "hf CLI not found. Set HF_BIN=/path/to/hf or activate its environment." >&2
  exit 1
fi

[[ -d "${STAGE_DIR}" ]] || {
  echo "Release stage not found: ${STAGE_DIR}" >&2
  echo "Run scripts/upload_hf_release.sh --prepare-only first." >&2
  exit 1
}
[[ -f "${STAGE_DIR}/SHA256SUMS" ]] || {
  echo "Missing SHA256SUMS in release stage: ${STAGE_DIR}" >&2
  exit 1
}

echo "Verifying the persistent release stage..."
(
  cd "${STAGE_DIR}"
  sha256sum -c SHA256SUMS
)

"${HF}" auth whoami
echo "Uploading ${STAGE_DIR}"
echo "Destination: https://huggingface.co/${REPO_ID} (private)"

set +e
"${HF}" upload "${REPO_ID}" "${STAGE_DIR}" . \
  --repo-type model \
  --private \
  --commit-message "Release original MAMA-SYNTH challenge artifacts"
status=$?
set -e

if [[ ${status} -ne 0 ]]; then
  echo
  echo "Upload was interrupted or failed (exit ${status})."
  echo "Re-run this same script; Hugging Face will reuse uploaded content."
  exit "${status}"
fi

echo "Upload complete: https://huggingface.co/${REPO_ID}"

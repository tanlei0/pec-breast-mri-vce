#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Download and verify the 100 public Yunnan DCE-MRI archives from Zenodo.

Usage:
  bash scripts/download_yunnan100.sh [OUTPUT_DIR]

OUTPUT_DIR defaults to data/raw/yunnan100_zips. Interrupted aria2c or curl
downloads can be resumed by running the same command again.
EOF
}

if [[ $# -gt 1 ]]; then
  usage >&2
  exit 2
fi
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

OUT_DIR="${1:-data/raw/yunnan100_zips}"
BASE_URL="https://zenodo.org/records/8068383/files"

command -v unzip >/dev/null 2>&1 || {
  echo "Missing required command: unzip. Install it and rerun this script." >&2
  exit 1
}
if ! command -v aria2c >/dev/null 2>&1 && ! command -v curl >/dev/null 2>&1; then
  echo "Missing downloader: install aria2c (recommended) or curl, then rerun." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

for case_number in $(seq 1 100); do
  target="${OUT_DIR}/${case_number}.zip"
  url="${BASE_URL}/${case_number}.zip?download=1"

  if [[ -f "${target}" ]] && unzip -tq "${target}" >/dev/null 2>&1; then
    echo "[skip] verified ${target}"
    continue
  fi
  if [[ -f "${target}" && ! -f "${target}.aria2" ]]; then
    echo "Existing archive is incomplete or invalid: ${target}" >&2
    echo "Move or remove that single file, then rerun this resumable script." >&2
    exit 1
  fi

  echo "[download] ${case_number}/100"
  if command -v aria2c >/dev/null 2>&1; then
    [[ -f "${target}.aria2" ]] && echo "[resume] ${target}"
    aria2c --continue=true --max-connection-per-server=8 --split=8 \
      --dir="${OUT_DIR}" --out="${case_number}.zip" "${url}"
  else
    partial="${target}.part"
    curl --location --fail --show-error --retry 8 --retry-all-errors \
      --continue-at - --output "${partial}" "${url}"
    mv "${partial}" "${target}"
  fi
  unzip -tq "${target}" >/dev/null
done

echo "[done] verified 100 archives in ${OUT_DIR}"
echo "Dataset: https://zenodo.org/records/8068383 (CC BY 4.0)"

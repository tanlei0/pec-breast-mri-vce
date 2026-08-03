#!/usr/bin/env python3
"""Fail if the release tree contains private paths, model blobs, or medical files."""

from __future__ import annotations

import subprocess
from pathlib import Path


FORBIDDEN_TEXT = ("/" + "data/users/", "/" + "home/", "mamasynth_" + "project")
FORBIDDEN_SUFFIXES = (".dcm", ".mha", ".mhd", ".nii", ".nii.gz", ".pt", ".pth", ".ckpt", ".safetensors")
MAX_BYTES = 100 * 1024 * 1024


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        text=True,
    )
    errors: list[str] = []
    for relative in tracked.splitlines():
        path = root / relative
        if not path.is_file():
            continue
        lower = relative.lower()
        if lower.endswith(FORBIDDEN_SUFFIXES):
            errors.append(f"forbidden artifact: {relative}")
        if path.stat().st_size > MAX_BYTES:
            errors.append(f"file exceeds 100 MiB: {relative}")
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".pdf"}:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for marker in FORBIDDEN_TEXT:
            if marker in content:
                errors.append(f"private path marker {marker!r}: {relative}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Release audit passed for {len(tracked.splitlines())} files.")


if __name__ == "__main__":
    main()

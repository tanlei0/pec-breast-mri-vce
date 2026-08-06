#!/usr/bin/env python3
"""Fail if the release tree contains private paths, model blobs, or medical files."""

from __future__ import annotations

import subprocess
from pathlib import Path


FORBIDDEN_TEXT = ("/" + "data/users/", "/" + "home/", "mamasynth_" + "project")
FORBIDDEN_SUFFIXES = (".dcm", ".mha", ".mhd", ".nii", ".nii.gz", ".pt", ".pth", ".ckpt", ".safetensors")
MAX_BYTES = 100 * 1024 * 1024
EXCLUDED_DIRS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "checkpoints",
    "data",
    "dist",
    "models",
    "outputs",
    "release_stage",
    "venv",
    "weights",
}


def release_files(root: Path) -> list[str]:
    if (root / ".git").exists():
        listed = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=root,
            text=True,
        )
        return [relative for relative in listed.splitlines() if relative]
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and not any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts)
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    files = release_files(root)
    errors: list[str] = []
    for relative in files:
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
    source = "Git index" if (root / ".git").exists() else "recursive ZIP-safe discovery"
    print(f"Release audit passed for {len(files)} files ({source}).")


if __name__ == "__main__":
    main()

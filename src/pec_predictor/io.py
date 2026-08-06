from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"config is not a mapping: {path}")
    return data


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"no records found in {path}")
    return rows


def read_mha(path: str | Path) -> tuple[np.ndarray, sitk.Image]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    return np.squeeze(array).astype(np.float32), image


def finite_values(array: np.ndarray) -> np.ndarray:
    values = array[np.isfinite(array)].astype(np.float64)
    if values.size == 0:
        raise ValueError("array has no finite values")
    return values


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_normalization(
    *,
    config: dict[str, Any],
    checkpoint_path: str | Path,
    checkpoint: dict[str, Any] | None = None,
    explicit_path: str | Path | None = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Resolve PEC token normalization for both training and HF layouts.

    Resolution order is explicit JSON, a JSON beside the checkpoint, embedded
    checkpoint metadata, and finally the training cache recorded in the config.
    """

    checkpoint_path = Path(checkpoint_path)
    candidates: list[Path] = []
    if explicit_path is not None:
        explicit = Path(explicit_path)
        if not explicit.is_file():
            raise FileNotFoundError(f"normalization file does not exist: {explicit}")
        candidates.append(explicit)
    sibling = checkpoint_path.parent / "normalization.json"
    if sibling not in candidates:
        candidates.append(sibling)

    for path in candidates:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return _normalization_arrays(payload, source=str(path.resolve())), str(path.resolve())

    if checkpoint is not None and isinstance(checkpoint.get("normalization"), dict):
        source = f"{checkpoint_path.resolve()}::normalization"
        return _normalization_arrays(checkpoint["normalization"], source=source), source

    cache_dir = Path(config["data"]["cache_dir"])
    fallback = cache_dir / "normalization.json"
    if fallback.is_file():
        payload = json.loads(fallback.read_text(encoding="utf-8"))
        return _normalization_arrays(payload, source=str(fallback.resolve())), str(fallback.resolve())

    embedded = f"{checkpoint_path.resolve()}::normalization" if checkpoint is not None else "checkpoint metadata"
    searched = [str(path) for path in candidates] + [embedded, str(fallback)]
    raise FileNotFoundError("PEC normalization was not found; checked: " + ", ".join(searched))


def _normalization_arrays(payload: dict[str, Any], *, source: str) -> dict[str, np.ndarray]:
    if "value_mean" not in payload or "value_std" not in payload:
        raise KeyError(f"{source}: normalization requires value_mean and value_std")
    mean = np.asarray(payload["value_mean"], dtype=np.float32)
    std = np.asarray(payload["value_std"], dtype=np.float32)
    if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
        raise ValueError(f"{source}: invalid normalization shapes mean={mean.shape}, std={std.shape}")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(std)) or np.any(std <= 0):
        raise ValueError(f"{source}: normalization contains non-finite values or non-positive std")
    return {"value_mean": mean, "value_std": std}

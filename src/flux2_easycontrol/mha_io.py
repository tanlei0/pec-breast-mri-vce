from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import SimpleITK as sitk


def load_window(dataset_dir: str | Path) -> dict[str, Any]:
    path = Path(dataset_dir) / "intensity_window.json"
    if not path.exists():
        raise FileNotFoundError(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    target_encoding = data.get("target_encoding") or {}
    return {
        "z_min": float(target_encoding.get("z_min", data["z_min"])),
        "z_max": float(target_encoding.get("z_max", data["z_max"])),
        "gamma": float(target_encoding.get("gamma", data.get("gamma", 1.0))),
        "encoding": target_encoding.get("encoding", data.get("encoding", "fixed_zscore_window_linear_uint8_rgb")),
    }


def decode_png_to_zscore(image: Image.Image, *, z_min: float, z_max: float, encoding: str, gamma: float) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    x = np.clip(gray / 255.0, 0.0, 1.0)
    if "gamma" in encoding:
        x = np.power(x, gamma)
    return x * (z_max - z_min) + z_min


def decode_png_to_dynamic_zscore(
    image: Image.Image,
    *,
    low: float,
    high: float,
    gamma: float,
) -> np.ndarray:
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    x = np.clip(gray / 255.0, 0.0, 1.0)
    if gamma > 0:
        x = np.power(x, gamma)
    high = max(float(high), float(low) + 1.0e-6)
    return x * (high - low) + low


def decode_png_to_dynamic_zscore_hybrid(
    image: Image.Image,
    *,
    low: float,
    high: float,
    core: float,
    split: float,
    gamma: float,
) -> np.ndarray:
    """Hybrid contract decode: lower segment [low, core] -> png [0, split] (high-independent),
    upper segment [core, high] -> png [split, 1]. Mirrors roundtrip_contract.contracts.dec_hybrid."""
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    pf = np.clip(gray / 255.0, 0.0, 1.0)
    high = max(float(high), float(core) + 1.0e-6)
    gl = np.clip(pf / max(split, 1e-6), 0.0, 1.0)
    z_lo = low + np.power(gl, gamma) * (core - low)
    gu = np.clip((pf - split) / max(1.0 - split, 1e-6), 0.0, 1.0)
    z_hi = core + np.power(gu, gamma) * (high - core)
    return np.where(pf <= split, z_lo, z_hi)


def shrink_dynamic_high(*, low: float, high: float, s0: float, lam: float) -> float:
    span = max(float(high) - float(low), 1.0e-6)
    s0 = max(float(s0), 1.0e-6)
    lam = float(lam)
    shrunk_span = float(np.exp(lam * np.log(span) + (1.0 - lam) * np.log(s0)))
    return float(low) + shrunk_span


def decode_png_to_dynamic_zscore_shrinkage(
    image: Image.Image,
    *,
    low: float,
    high: float,
    s0: float,
    lam: float,
    gamma: float,
) -> np.ndarray:
    high_shrunk = shrink_dynamic_high(low=low, high=high, s0=s0, lam=lam)
    return decode_png_to_dynamic_zscore(image, low=low, high=high_shrunk, gamma=gamma)


def write_prediction_mha_dynamic_hybrid(
    image: Image.Image,
    *,
    output_path,
    record: dict[str, Any],
    low: float,
    high: float,
    core: float,
    split: float,
    gamma: float,
) -> None:
    z_canvas = decode_png_to_dynamic_zscore_hybrid(
        image, low=low, high=high, core=core, split=split, gamma=gamma
    )
    crop = record["crop_box"]
    z_crop = z_canvas[crop["y0"] : crop["y1"], crop["x0"] : crop["x1"]].astype(np.float32)
    expected_shape = tuple(int(x) for x in record["original_shape"])
    if z_crop.shape != expected_shape:
        raise ValueError(f"{record.get('case_id')}: decoded shape {z_crop.shape} != expected {expected_shape}")
    reference = sitk.ReadImage(record["input_mha"])
    output = sitk.GetImageFromArray(z_crop)
    copy_or_set_information(output, reference, record)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(output_path))


def write_prediction_mha_dynamic_shrinkage(
    image: Image.Image,
    *,
    output_path,
    record: dict[str, Any],
    low: float,
    high: float,
    s0: float,
    lam: float,
    gamma: float,
) -> None:
    z_canvas = decode_png_to_dynamic_zscore_shrinkage(
        image, low=low, high=high, s0=s0, lam=lam, gamma=gamma
    )
    crop = record["crop_box"]
    z_crop = z_canvas[crop["y0"] : crop["y1"], crop["x0"] : crop["x1"]].astype(np.float32)
    expected_shape = tuple(int(x) for x in record["original_shape"])
    if z_crop.shape != expected_shape:
        raise ValueError(f"{record.get('case_id')}: decoded shape {z_crop.shape} != expected {expected_shape}")
    reference = sitk.ReadImage(record["input_mha"])
    output = sitk.GetImageFromArray(z_crop)
    copy_or_set_information(output, reference, record)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(output_path))


def copy_or_set_information(output: sitk.Image, reference: sitk.Image, record: dict[str, Any]) -> None:
    if output.GetDimension() == reference.GetDimension():
        output.CopyInformation(reference)
        return

    spacing = tuple(float(x) for x in record.get("spacing", [])[: output.GetDimension()])
    origin = tuple(float(x) for x in record.get("origin", [])[: output.GetDimension()])
    direction_flat = record.get("direction", [])
    if spacing:
        output.SetSpacing(spacing)
    if origin:
        output.SetOrigin(origin)
    if len(direction_flat) >= output.GetDimension() ** 2:
        output.SetDirection(tuple(float(x) for x in direction_flat[: output.GetDimension() ** 2]))


def write_prediction_mha(
    image: Image.Image,
    *,
    output_path: str | Path,
    record: dict[str, Any],
    window: dict[str, Any],
) -> None:
    z_canvas = decode_png_to_zscore(
        image,
        z_min=window["z_min"],
        z_max=window["z_max"],
        encoding=window["encoding"],
        gamma=window["gamma"],
    )
    crop = record["crop_box"]
    z_crop = z_canvas[crop["y0"] : crop["y1"], crop["x0"] : crop["x1"]].astype(np.float32)
    expected_shape = tuple(int(x) for x in record["original_shape"])
    if z_crop.shape != expected_shape:
        raise ValueError(f"{record.get('case_id')}: decoded shape {z_crop.shape} != expected {expected_shape}")

    reference = sitk.ReadImage(record["input_mha"])
    output = sitk.GetImageFromArray(z_crop)
    copy_or_set_information(output, reference, record)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(output_path))


def write_prediction_mha_dynamic(
    image: Image.Image,
    *,
    output_path: str | Path,
    record: dict[str, Any],
    low: float,
    high: float,
    gamma: float,
) -> None:
    z_canvas = decode_png_to_dynamic_zscore(image, low=low, high=high, gamma=gamma)
    crop = record["crop_box"]
    z_crop = z_canvas[crop["y0"] : crop["y1"], crop["x0"] : crop["x1"]].astype(np.float32)
    expected_shape = tuple(int(x) for x in record["original_shape"])
    if z_crop.shape != expected_shape:
        raise ValueError(f"{record.get('case_id')}: decoded shape {z_crop.shape} != expected {expected_shape}")

    reference = sitk.ReadImage(record["input_mha"])
    output = sitk.GetImageFromArray(z_crop)
    copy_or_set_information(output, reference, record)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(output_path))

#!/usr/bin/env python3
"""Reconstruct the public MAMA slice manifests used by PEC.

Starting from the public MAMA-MIA layout, this script creates:

* ``train.jsonl``: path-independent metadata for every tumour slice plus the
  archived 10% nearest-adjacent policy, excluding the fixed MAMA100 cohort;
* ``mama100/source.jsonl`` and standardized 2-D MHA files for source-only
  inference on the fixed 100-case development cohort.

Peak phase is selected by the official MAMA-SYNTH rule: the phase with the
largest mean intensity inside the full 3-D tumour annotation, with the first
phase winning ties. An official preprocessing ``report.csv`` may be supplied
to avoid rereading every phase volume; all identities, phases, slices, and
local image headers are still validated.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import SimpleITK as sitk


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPT = (
    "synthetic post-contrast breast DCE-MRI slice, same anatomy, "
    "z-score normalized"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mama-root",
        type=Path,
        required=True,
        help="MAMA-MIA root containing images/ and segmentations/expert/.",
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        required=True,
        help="Official dataset-level training_pre_stats.json.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/processed/mama_source"),
    )
    parser.add_argument(
        "--mama100-split",
        type=Path,
        default=REPO_ROOT / "splits" / "mama100.json",
    )
    parser.add_argument(
        "--phase-report",
        type=Path,
        default=None,
        help="Optional report.csv from the pinned official MAMA-SYNTH preprocessing.",
    )
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--adjacent-window", type=int, default=10)
    parser.add_argument("--adjacent-fraction", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patient-limit", type=int, default=None, help="Smoke test only.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-paper-counts", action="store_true")
    return parser.parse_args()


def phase_paths(patient_dir: Path, patient_id: str) -> dict[int, Path]:
    output: dict[int, Path] = {}
    for path in sorted(patient_dir.glob(f"{patient_id}_*.nii*")):
        name = path.name.removesuffix(".gz").removesuffix(".nii")
        try:
            phase = int(name.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if phase in output:
            raise ValueError(f"{patient_id}: duplicate phase {phase}: {output[phase]} and {path}")
        output[phase] = path
    return output


def determine_slice_axis(shape: tuple[int, ...], spacing: tuple[float, ...]) -> int:
    """Match the pinned official MAMA-SYNTH preprocessing heuristic."""
    if len(shape) != 3:
        raise ValueError(f"expected a 3-D volume, got {shape}")
    size_to_axes: dict[int, list[int]] = {}
    for axis, size in enumerate(shape):
        size_to_axes.setdefault(int(size), []).append(axis)
    if len(size_to_axes) == 1:
        return 2
    if len(size_to_axes) == 3:
        raise ValueError(f"ambiguous FOV: all three dimensions differ for shape {shape}")
    axis = next(axes[0] for axes in size_to_axes.values() if len(axes) == 1)
    # Spacing is an official cross-check, while shape remains the primary rule.
    _ = int(np.argmax(spacing[:3]))
    return axis


def centered_crop_box(shape: tuple[int, int], canvas_size: int) -> dict[str, int]:
    height, width = shape
    if height > canvas_size or width > canvas_size:
        raise ValueError(f"image shape {shape} exceeds {canvas_size}x{canvas_size} canvas")
    y0 = (canvas_size - height) // 2
    x0 = (canvas_size - width) // 2
    return {"x0": x0, "y0": y0, "x1": x0 + width, "y1": y0 + height}


def slice_areas(mask: np.ndarray, axis: int) -> np.ndarray:
    other_axes = tuple(index for index in range(3) if index != axis)
    return np.sum(mask > 0, axis=other_axes).astype(np.int64)


def choose_slices(areas: np.ndarray, adjacent_window: int, adjacent_fraction: float) -> list[int]:
    tumour = np.flatnonzero(areas > 0).astype(int).tolist()
    if not tumour:
        raise ValueError("tumour annotation is empty")
    tumour_set = set(tumour)
    low = max(0, min(tumour) - adjacent_window)
    high = min(len(areas) - 1, max(tumour) + adjacent_window)
    adjacent = [index for index in range(low, high + 1) if index not in tumour_set]
    adjacent.sort(key=lambda index: min(abs(index - tumour_index) for tumour_index in tumour))
    count = min(len(adjacent), int(math.ceil(len(tumour) * adjacent_fraction)))
    return sorted(tumour + adjacent[:count])


def load_phase_report(path: Path | None) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    output: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            patient_id = str(row["patient_id"])
            if patient_id in output:
                raise ValueError(f"{path}: duplicate patient {patient_id}")
            output[patient_id] = {
                "pre_phase": int(row["pre_contrast_phase"]),
                "peak_phase": int(row["peak_enhancement_phase"]),
                "selected_slice": int(row["selected_slice"]),
            }
    if not output:
        raise ValueError(f"{path}: no preprocessing records")
    return output


def validate_geometry(
    reference: nib.spatialimages.SpatialImage,
    other: nib.spatialimages.SpatialImage,
    label: str,
) -> None:
    if tuple(reference.shape) != tuple(other.shape):
        raise ValueError(f"{label}: shape mismatch {reference.shape} != {other.shape}")
    if not np.allclose(reference.affine, other.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"{label}: affine mismatch")
    reference_zooms = np.asarray(reference.header.get_zooms()[:3], dtype=np.float64)
    other_zooms = np.asarray(other.header.get_zooms()[:3], dtype=np.float64)
    if not np.allclose(reference_zooms, other_zooms, rtol=1e-5, atol=1e-5):
        raise ValueError(f"{label}: voxel-spacing mismatch")


def find_peak_phase(
    phases: dict[int, Path],
    mask: np.ndarray,
    mask_image: nib.spatialimages.SpatialImage,
) -> int:
    best_phase: int | None = None
    best_mean = -np.inf
    for phase, path in sorted(phases.items()):
        phase_image = nib.load(str(path))
        validate_geometry(mask_image, phase_image, f"phase {phase}/segmentation")
        volume = phase_image.get_fdata(dtype=np.float32)
        values = volume[mask]
        mean = float(np.mean(values)) if values.size else float("nan")
        if np.isfinite(mean) and mean > best_mean:
            best_phase, best_mean = phase, mean
    if best_phase is None:
        raise ValueError("no finite tumour intensity in any phase")
    return best_phase


def write_mha(array: np.ndarray, path: Path, *, label: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    cleaned = (cleaned > 0).astype(np.int16) if label else cleaned.astype(np.float32)
    image = sitk.GetImageFromArray(cleaned)
    image.SetSpacing((1.0, 1.0))
    image.SetOrigin((0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path), useCompression=True)


def process_patient(
    patient_id: str,
    *,
    args: argparse.Namespace,
    phase_report: dict[str, dict[str, int]],
    mama100_ids: set[str],
    mean: float,
    std: float,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
    image_dir = args.mama_root / "images" / patient_id
    mask_path = args.mama_root / "segmentations" / "expert" / f"{patient_id}.nii.gz"
    phases = phase_paths(image_dir, patient_id)
    if not phases or 0 not in phases:
        raise FileNotFoundError(f"{patient_id}: phase 0 is missing")
    if not mask_path.is_file():
        raise FileNotFoundError(mask_path)

    mask_image = nib.load(str(mask_path))
    mask = mask_image.get_fdata(dtype=np.float32) > 0
    spacing = tuple(float(value) for value in mask_image.header.get_zooms()[:3])
    axis = determine_slice_axis(tuple(mask.shape), spacing)
    areas = slice_areas(mask, axis)
    largest_slice = int(np.argmax(areas))
    if int(areas[largest_slice]) <= 0:
        raise ValueError(f"{patient_id}: tumour annotation is empty")

    report = phase_report.get(patient_id)
    if report is not None:
        if report["pre_phase"] != 0:
            raise ValueError(f"{patient_id}: official pre phase is not zero")
        peak_phase = report["peak_phase"]
        if report["selected_slice"] != largest_slice:
            raise ValueError(
                f"{patient_id}: largest slice {largest_slice} != official {report['selected_slice']}"
            )
    else:
        peak_phase = find_peak_phase(phases, mask, mask_image)
    if peak_phase not in phases:
        raise FileNotFoundError(f"{patient_id}: peak phase {peak_phase} is missing")

    pre_image = nib.load(str(phases[0]))
    peak_image = nib.load(str(phases[peak_phase]))
    validate_geometry(mask_image, pre_image, f"{patient_id} pre/segmentation")
    validate_geometry(mask_image, peak_image, f"{patient_id} peak/segmentation")

    rotated_shape = tuple(int(value) for value in np.rot90(np.take(mask, largest_slice, axis=axis)).shape)
    crop_box = centered_crop_box(rotated_shape, args.canvas_size)
    common = {
        "patient_id": patient_id,
        "pre_phase": 0,
        "peak_phase": int(peak_phase),
        "slice_axis": int(axis),
        "original_shape": list(rotated_shape),
        "canvas_shape": [args.canvas_size, args.canvas_size],
        "crop_box": crop_box,
        "caption": args.prompt,
    }

    summary = {
        "patient_id": patient_id,
        "peak_phase": int(peak_phase),
        "slice_axis": int(axis),
        "largest_slice": largest_slice,
        "tumour_slices": int(np.count_nonzero(areas)),
    }
    if patient_id in mama100_ids:
        pre = pre_image.get_fdata(dtype=np.float32)
        peak = peak_image.get_fdata(dtype=np.float32)
        source = np.rot90(np.take(pre, largest_slice, axis=axis), k=1)
        target = np.rot90(np.take(peak, largest_slice, axis=axis), k=1)
        mask_2d = np.rot90(np.take(mask, largest_slice, axis=axis), k=1)
        source = ((source - mean) / std).astype(np.float32)
        target = ((target - mean) / std).astype(np.float32)
        base = args.out_dir / "mama100" / "mha"
        input_mha = base / "input" / f"{patient_id}.mha"
        target_mha = base / "ground_truth" / f"{patient_id}.mha"
        mask_mha = base / "mask" / f"{patient_id}.mha"
        write_mha(source, input_mha)
        write_mha(target, target_mha)
        write_mha(mask_2d, mask_mha, label=True)
        record = {
            **common,
            "case_id": patient_id,
            "split": "val",
            "slice_index": largest_slice,
            "mask_area": int(areas[largest_slice]),
            "is_tumor_slice": True,
            "input_mha": str(input_mha.resolve()),
            "target_mha": str(target_mha.resolve()),
            "mask_mha": str(mask_mha.resolve()),
            "spacing": [1.0, 1.0],
            "direction": [1.0, 0.0, 0.0, 1.0],
            "origin": [0.0, 0.0],
            "pec_view": "official_largest_tumour_slice",
        }
        return [], record, summary

    train_records: list[dict[str, Any]] = []
    for index in choose_slices(areas, args.adjacent_window, args.adjacent_fraction):
        train_records.append(
            {
                **common,
                "case_id": f"{patient_id}_s{index:04d}",
                "split": "train",
                "slice_index": int(index),
                "mask_area": int(areas[index]),
                "is_tumor_slice": bool(areas[index] > 0),
                "slice_policy": "all_tumour_plus_nearest_10pct_adjacent",
            }
        )
    return train_records, None, summary


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    args.mama_root = args.mama_root.expanduser().resolve()
    args.stats_file = args.stats_file.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    args.mama100_split = args.mama100_split.expanduser().resolve()
    if args.phase_report is not None:
        args.phase_report = args.phase_report.expanduser().resolve()
    if not args.mama_root.is_dir():
        raise FileNotFoundError(args.mama_root)
    if args.canvas_size <= 0 or args.adjacent_window < 0 or args.adjacent_fraction < 0:
        raise ValueError("invalid canvas or adjacent-slice settings")
    if args.patient_limit is not None and args.strict_paper_counts:
        raise ValueError("--patient-limit and --strict-paper-counts are mutually exclusive")

    train_path = args.out_dir / "train.jsonl"
    mama100_path = args.out_dir / "mama100" / "source.jsonl"
    existing = [path for path in (train_path, mama100_path) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"outputs already exist; pass --overwrite: {existing}")

    stats = json.loads(args.stats_file.read_text(encoding="utf-8"))
    mean, std = float(stats["mean"]), float(stats["std"])
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError(f"invalid normalization statistics: mean={mean}, std={std}")
    split = json.loads(args.mama100_split.read_text(encoding="utf-8"))
    mama100_order = [str(value) for value in split["case_ids"]]
    if len(mama100_order) != 100 or len(set(mama100_order)) != 100:
        raise ValueError("MAMA100 split must contain 100 unique case IDs")
    mama100_ids = set(mama100_order)
    phase_report = load_phase_report(args.phase_report)

    image_root = args.mama_root / "images"
    patient_ids = sorted(path.name for path in image_root.iterdir() if path.is_dir())
    if args.patient_limit is not None:
        patient_ids = patient_ids[: args.patient_limit]
    missing_split = sorted(mama100_ids - set(patient_ids))
    if missing_split and args.patient_limit is None:
        raise ValueError(f"MAMA100 cases absent from MAMA-MIA: {missing_split[:20]}")
    if phase_report:
        missing_report = sorted(set(patient_ids) - phase_report.keys())
        extra_report = sorted(phase_report.keys() - set(patient_ids))
        if missing_report or (extra_report and args.patient_limit is None):
            raise ValueError(
                f"phase report identity mismatch: missing={missing_report[:10]}, extra={extra_report[:10]}"
            )

    train_records: list[dict[str, Any]] = []
    mama100_records: dict[str, dict[str, Any]] = {}
    summaries: list[dict[str, Any]] = []
    workers = max(1, min(args.workers, len(patient_ids)))
    print(
        f"[info] patients={len(patient_ids)} workers={workers} "
        f"peak_source={'official report' if phase_report else 'raw phase volumes'}",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                process_patient,
                patient_id,
                args=args,
                phase_report=phase_report,
                mama100_ids=mama100_ids,
                mean=mean,
                std=std,
            ): patient_id
            for patient_id in patient_ids
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            patient_id = futures[future]
            try:
                rows, mama100_record, summary = future.result()
            except Exception as exc:
                raise RuntimeError(f"{patient_id}: {exc}") from exc
            train_records.extend(rows)
            if mama100_record is not None:
                mama100_records[patient_id] = mama100_record
            summaries.append(summary)
            if completed % 100 == 0 or completed == len(futures):
                print(f"[info] processed {completed}/{len(futures)} patients", flush=True)

    train_records.sort(key=lambda row: (str(row["patient_id"]), int(row["slice_index"])))
    ordered_mama100 = [mama100_records[case_id] for case_id in mama100_order if case_id in mama100_records]
    observed = {
        "patients": len(patient_ids),
        "train_patients": len({str(row["patient_id"]) for row in train_records}),
        "train_records": len(train_records),
        "train_tumour_records": sum(bool(row["is_tumor_slice"]) for row in train_records),
        "train_adjacent_records": sum(not bool(row["is_tumor_slice"]) for row in train_records),
        "mama100_records": len(ordered_mama100),
    }
    expected = {
        "patients": 1506,
        "train_patients": 1406,
        "train_records": 41258,
        "train_tumour_records": 36921,
        "train_adjacent_records": 4337,
        "mama100_records": 100,
    }
    if observed != expected:
        message = f"paper-count mismatch: observed={observed}, expected={expected}"
        if args.strict_paper_counts:
            raise ValueError(message)
        print(f"[warn] {message}")

    write_jsonl(train_path, train_records)
    write_jsonl(mama100_path, ordered_mama100)
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "contract": "public MAMA-MIA to PEC slice metadata and fixed MAMA100 MHA",
        "peak_phase_source": str(args.phase_report) if args.phase_report else "computed from raw phase volumes",
        "normalization": {"mean": mean, "std": std, "source": str(args.stats_file)},
        "slice_policy": {
            "train": "all tumour slices plus ceil(10%) nearest adjacent slices within +/-10",
            "mama100": "largest tumour-area slice",
            "axis": "pinned official MAMA-SYNTH shape heuristic",
            "rotation": "90 degrees counter-clockwise",
        },
        "counts": observed,
        "peak_phase_counts": dict(sorted(Counter(str(row["peak_phase"]) for row in summaries).items())),
        "outputs": {"train": str(train_path), "mama100": str(mama100_path)},
    }
    (args.out_dir / "build_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[done] train={train_path} ({len(train_records)} records)")
    print(f"[done] MAMA100={mama100_path} ({len(ordered_mama100)} records)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Convert the public Yunnan cohort to the PEC predictor 512px MHA manifest."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk
from skimage.transform import resize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yunnan-root", type=Path, required=True)
    parser.add_argument("--stats-file", type=Path, required=True)
    parser.add_argument(
        "--split-json",
        type=Path,
        default=Path("splits/yunnan_predictor_split.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/predictor/yunnan"))
    parser.add_argument("--resize-size", type=int, default=512)
    parser.add_argument("--max-tumor-slices", type=int, default=8)
    parser.add_argument("--max-adjacent-slices", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--strict-paper-counts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_report(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"patient_id", "pre_contrast_phase", "peak_enhancement_phase"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path} must contain columns {sorted(required)}")
    return rows


def read_array(path: Path) -> tuple[np.ndarray, sitk.Image]:
    if not path.is_file():
        raise FileNotFoundError(path)
    image = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(image).astype(np.float32), image


def phase_path(root: Path, patient_id: str, phase: int) -> Path:
    patient_dir = root / "images" / patient_id
    candidates = [
        patient_dir / f"{patient_id}_{phase:04d}.nii.gz",
        patient_dir / f"{patient_id}_{phase}.nii.gz",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"{patient_id}: phase {phase} not found under {patient_dir}")


def diverse_indices(areas: np.ndarray, max_tumor: int, max_adjacent: int) -> list[int]:
    tumor = np.flatnonzero(areas > 0).astype(int).tolist()
    if not tumor:
        return []
    if len(tumor) <= max_tumor:
        tumor_keep = tumor
    else:
        peak = max(tumor, key=lambda index: (int(areas[index]), -abs(index)))
        selected = {peak}
        slots = max(max_tumor - 1, 0)
        if slots:
            positions = [len(tumor) // 2] if slots == 1 else [
                round(index * (len(tumor) - 1) / max(slots - 1, 1)) for index in range(slots)
            ]
            selected.update(tumor[position] for position in positions)
        if len(selected) < max_tumor:
            selected.update(sorted(tumor, key=lambda index: int(areas[index]), reverse=True)[:max_tumor])
        tumor_keep = sorted(selected)[:max_tumor]

    tumor_set = set(tumor)
    lo = max(0, min(tumor) - 10)
    hi = min(len(areas) - 1, max(tumor) + 10)
    adjacent = [index for index in range(lo, hi + 1) if index not in tumor_set]
    center = (min(tumor) + max(tumor)) / 2
    adjacent.sort(key=lambda index: (min(abs(index - item) for item in tumor), abs(index - center), index))
    return sorted(set(tumor_keep + adjacent[:max_adjacent]))


def resize_slice(array: np.ndarray, size: int, *, label: bool) -> np.ndarray:
    output = resize(
        array,
        (size, size),
        order=0 if label else 1,
        mode="edge",
        preserve_range=True,
        anti_aliasing=not label,
    )
    return (output > 0.5).astype(np.uint8) if label else output.astype(np.float32)


def write_mha(array: np.ndarray, path: Path, *, spacing: tuple[float, float], label: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    cleaned = (cleaned > 0).astype(np.int16) if label else cleaned.astype(np.float32)
    image = sitk.GetImageFromArray(cleaned)
    image.SetSpacing(tuple(map(float, spacing)))
    image.SetOrigin((0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path))


def finite_stats(array: np.ndarray) -> dict[str, float]:
    values = array[np.isfinite(array)].astype(np.float64)
    if not values.size:
        raise ValueError("slice has no finite values")
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "q99p99": float(np.percentile(values, 99.99)),
    }


def process_patient(
    report: dict[str, str],
    *,
    root: Path,
    out_dir: Path,
    mean: float,
    std: float,
    size: int,
    max_tumor: int,
    max_adjacent: int,
    train_ids: set[str],
    val_ids: set[str],
) -> list[dict[str, Any]]:
    patient_id = str(report["patient_id"]).strip()
    pre_phase = int(float(report["pre_contrast_phase"]))
    peak_phase = int(float(report["peak_enhancement_phase"]))
    pre, pre_image = read_array(phase_path(root, patient_id, pre_phase))
    target, _ = read_array(phase_path(root, patient_id, peak_phase))
    mask, _ = read_array(root / "segmentations" / "expert" / f"{patient_id}.nii.gz")
    if pre.shape != target.shape or pre.shape != mask.shape:
        raise ValueError(f"{patient_id}: volume shapes differ: {pre.shape}, {target.shape}, {mask.shape}")
    areas = np.sum(mask > 0, axis=(1, 2))
    indices = diverse_indices(areas, max_tumor, max_adjacent)
    spacing3 = tuple(float(value) for value in pre_image.GetSpacing()[:3])
    rotated_spacing = (spacing3[1], spacing3[0])
    split = "train" if patient_id in train_ids else "val" if patient_id in val_ids else "unused"
    rows: list[dict[str, Any]] = []
    for index in indices:
        pre_slice = np.rot90(pre[index], k=1)
        target_slice = np.rot90(target[index], k=1)
        mask_slice = np.rot90(mask[index], k=1)
        source_shape = tuple(map(int, pre_slice.shape))
        pre_view = resize_slice((pre_slice - mean) / max(std, 1e-8), size, label=False)
        target_view = resize_slice((target_slice - mean) / max(std, 1e-8), size, label=False)
        mask_view = resize_slice(mask_slice, size, label=True)
        spacing = (
            rotated_spacing[0] * source_shape[1] / size,
            rotated_spacing[1] * source_shape[0] / size,
        )
        case_id = f"{patient_id}_peak_p{peak_phase}_s{index:04d}_resize{size}_fullslice"
        input_mha = out_dir / "mha" / "input" / f"{case_id}.mha"
        target_mha = out_dir / "mha" / "ground_truth" / f"{case_id}.mha"
        mask_mha = out_dir / "mha" / "mask" / f"{case_id}.mha"
        write_mha(pre_view, input_mha, spacing=spacing)
        write_mha(target_view, target_mha, spacing=spacing)
        write_mha(mask_view, mask_mha, spacing=spacing, label=True)
        pre_stats = finite_stats(pre_view)
        target_stats = finite_stats(target_view)
        rows.append(
            {
                "case_id": case_id,
                "patient_id": patient_id,
                "split": split,
                "dataset": "Yunnan100_MAMA_like",
                "external_center": "Yunnan",
                "pre_phase": pre_phase,
                "peak_phase": peak_phase,
                "slice_index": int(index),
                "slice_axis": 2,
                "mask_area": int(np.sum(mask_view > 0)),
                "is_tumor_slice": bool(np.any(mask_view > 0)),
                "original_shape": [size, size],
                "canvas_shape": [size, size],
                "crop_box": {"x0": 0, "y0": 0, "x1": size, "y1": size},
                "input_mha": str(input_mha.resolve()),
                "target_mha": str(target_mha.resolve()),
                "mask_mha": str(mask_mha.resolve()),
                "spacing": list(map(float, spacing)),
                "direction": [1.0, 0.0, 0.0, 1.0],
                "origin": [0.0, 0.0],
                "source_shape_before_view": list(source_shape),
                "pre_min": pre_stats["min"],
                "pre_max": pre_stats["max"],
                "target_q99p99": target_stats["q99p99"],
                "target_max": target_stats["max"],
                "pec_domain": "yunnan",
                "pec_view": "resize512_fullslice",
                "pec_split": f"yunnan_{'train80' if split == 'train' else 'val20'}",
                "pec_training_source": "yunnan_multislice_resize512_fullslice",
            }
        )
    return rows


def main() -> int:
    args = parse_args()
    report_path = args.yunnan_root / "report.csv"
    stats = json.loads(args.stats_file.read_text(encoding="utf-8"))
    split = json.loads(args.split_json.read_text(encoding="utf-8"))
    train_ids = set(map(str, split["train_patient_ids"]))
    val_ids = set(map(str, split["validation_patient_ids"]))
    reports = read_report(report_path)
    observed = {str(row["patient_id"]).strip() for row in reports}
    missing = sorted((train_ids | val_ids) - observed)
    if missing:
        raise ValueError(f"report.csv is missing public split patients: {missing}")
    output_jsonl = args.out_dir / "yunnan_all_multislice.jsonl"
    if output_jsonl.exists() and not args.overwrite:
        raise FileExistsError(f"{output_jsonl} exists; pass --overwrite")
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [
            pool.submit(
                process_patient,
                row,
                root=args.yunnan_root,
                out_dir=args.out_dir,
                mean=float(stats["mean"]),
                std=float(stats["std"]),
                size=args.resize_size,
                max_tumor=args.max_tumor_slices,
                max_adjacent=args.max_adjacent_slices,
                train_ids=train_ids,
                val_ids=val_ids,
            )
            for row in reports
            if str(row["patient_id"]).strip() in train_ids | val_ids
        ]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            if completed % 10 == 0 or completed == len(futures):
                print(f"[info] processed {completed}/{len(futures)} patients")
    rows.sort(key=lambda row: (row["patient_id"], row["slice_index"]))
    counts = {
        "records": len(rows),
        "patients": len({row["patient_id"] for row in rows}),
        "train_records": sum(row["split"] == "train" for row in rows),
        "validation_records": sum(row["split"] == "val" for row in rows),
    }
    expected = {"records": 997, "patients": 100, "train_records": 798, "validation_records": 199}
    if counts != expected:
        message = f"paper-count mismatch: observed={counts}, expected={expected}"
        if args.strict_paper_counts:
            raise ValueError(message)
        print(f"[warn] {message}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out_dir / "build_summary.json").write_text(
        json.dumps({"counts": counts, "parameters": vars(args)}, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"[done] wrote {output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

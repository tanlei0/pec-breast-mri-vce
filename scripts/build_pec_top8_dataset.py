#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from PIL import Image


DEFAULT_PROMPT = (
    "synthetic early post-contrast axial breast DCE-MRI slice, full-breast field of view, "
    "same anatomy as pre-contrast, z-score normalized"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the axial, high-ROI PEC-v3 shared-high EasyControl dataset. "
            "Records are selected from the public MAMA slice manifest, while source, target, "
            "and mask PNGs are rebuilt from original 3-D NIfTI volumes using the PEC-v3 contract."
        )
    )
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mama-root", type=Path, required=True)
    parser.add_argument("--stats-file", type=Path, required=True)
    parser.add_argument("--centers", default="ISPY2,DUKE")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--patient-limit", type=int, default=None, help="Smoke mode: limit selected patients after sorting.")
    parser.add_argument("--record-limit", type=int, default=None, help="Smoke mode: limit records after patient top-k selection.")
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--strict-paper-counts", action="store_true")
    return parser.parse_args()


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_nifti(path: Path) -> tuple[np.ndarray, Any]:
    img = nib.load(str(path))
    return np.asanyarray(img.dataobj).astype(np.float32), img


def validate_geometry(reference: Any, other: Any, label: str) -> None:
    if tuple(reference.shape) != tuple(other.shape):
        raise ValueError(f"{label}: shape mismatch {reference.shape} != {other.shape}")
    if not np.allclose(reference.affine, other.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"{label}: affine mismatch")
    if not np.allclose(
        reference.header.get_zooms()[:3], other.header.get_zooms()[:3], rtol=1e-5, atol=1e-5
    ):
        raise ValueError(f"{label}: voxel-spacing mismatch")


def zscore(array: np.ndarray, mean: float, std: float) -> np.ndarray:
    if std == 0:
        return np.zeros_like(array, dtype=np.float32)
    return ((array.astype(np.float32) - mean) / std).astype(np.float32)


def phase_paths(patient_dir: Path, pid: str) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for path in sorted(patient_dir.glob(f"{pid}_*.nii.gz")):
        stem = path.name.replace(".nii.gz", "")
        try:
            out[int(stem.rsplit("_", 1)[1])] = path
        except (IndexError, ValueError):
            continue
    return out


def finite_values(array: np.ndarray) -> np.ndarray:
    values = array[np.isfinite(array)].astype(np.float64)
    if values.size == 0:
        raise ValueError("array has no finite values")
    return values


def extract_rotated(volume: np.ndarray, index: int, axis: int) -> np.ndarray:
    return np.rot90(np.take(volume, int(index), axis=int(axis)), k=1)


def center_pad_with_crop(array: np.ndarray, canvas_shape: tuple[int, int], crop_box: dict[str, Any], pad_value: float) -> np.ndarray:
    canvas = np.full(canvas_shape, float(pad_value), dtype=np.float32)
    x0 = int(crop_box["x0"])
    y0 = int(crop_box["y0"])
    x1 = int(crop_box["x1"])
    y1 = int(crop_box["y1"])
    h = min(array.shape[0], y1 - y0, canvas.shape[0] - y0)
    w = min(array.shape[1], x1 - x0, canvas.shape[1] - x0)
    if h <= 0 or w <= 0:
        raise ValueError(f"invalid crop_box={crop_box}, image_shape={array.shape}, canvas={canvas_shape}")
    canvas[y0 : y0 + h, x0 : x0 + w] = array[:h, :w]
    return canvas


def encode_uint8_rgb(array: np.ndarray, low: float, high: float, gamma: float) -> tuple[np.ndarray, dict[str, float]]:
    high = max(float(high), float(low) + 1e-6)
    values = finite_values(array)
    linear = np.clip((array.astype(np.float32) - float(low)) / (high - float(low)), 0.0, 1.0)
    encoded = np.power(linear, 1.0 / gamma) if gamma > 0 else linear
    gray = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    return rgb, {
        "low": float(low),
        "high": float(high),
        "clip_low_frac": float(np.mean(values < low)),
        "clip_high_frac": float(np.mean(values > high)),
    }


def patient_center(pid: str) -> str:
    return pid.split("_", 1)[0]


def select_records(rows: list[dict[str, Any]], centers: set[str], top_k: int) -> list[dict[str, Any]]:
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pid = str(row["patient_id"])
        if patient_center(pid) not in centers:
            continue
        if not bool(row.get("is_tumor_slice", False)):
            continue
        if float(row.get("mask_area", 0.0)) <= 0.0:
            continue
        by_patient[pid].append(row)

    selected: list[dict[str, Any]] = []
    for pid in sorted(by_patient):
        records = sorted(by_patient[pid], key=lambda item: float(item.get("mask_area", 0.0)), reverse=True)
        selected.extend(records[:top_k])
    return selected


def process_patient_task(payload: tuple[str, list[dict[str, Any]], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    pid, rows, cfg = payload
    mama_root = Path(cfg["mama_root"])
    out_dir = Path(cfg["out_dir"])
    mean = float(cfg["mean"])
    std = float(cfg["std"])
    gamma = float(cfg["gamma"])
    prompt = str(cfg["prompt"])

    patient_dir = mama_root / "images" / pid
    phases = phase_paths(patient_dir, pid)
    if 0 not in phases:
        return [], [], [f"{pid}: missing pre phase 0"]
    pre_vol, pre_image = load_nifti(phases[0])
    mask_vol, mask_image = load_nifti(mama_root / "segmentations" / "expert" / f"{pid}.nii.gz")
    validate_geometry(pre_image, mask_image, f"{pid} pre/segmentation")
    target_cache: dict[int, tuple[np.ndarray, Any]] = {}

    new_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    source_dir = out_dir / "cond_png"
    target_dir = out_dir / "target_png"
    mask_dir = out_dir / "mask_png"

    for row in rows:
        case_id = str(row["case_id"])
        try:
            peak_phase = int(row["peak_phase"])
            if peak_phase not in phases:
                raise FileNotFoundError(f"missing target phase {peak_phase}")
            if peak_phase not in target_cache:
                target_cache[peak_phase] = load_nifti(phases[peak_phase])
                validate_geometry(pre_image, target_cache[peak_phase][1], f"{pid} pre/peak")
            axis = int(row.get("slice_axis", 2))
            slice_index = int(row["slice_index"])
            pre = zscore(extract_rotated(pre_vol, slice_index, axis), mean, std)
            target = zscore(extract_rotated(target_cache[peak_phase][0], slice_index, axis), mean, std)
            mask = (extract_rotated(mask_vol, slice_index, axis) > 0).astype(np.float32)

            canvas_shape = tuple(int(x) for x in row.get("canvas_shape", [512, 512]))
            crop_box = row["crop_box"]
            pre_values = finite_values(pre)
            target_values = finite_values(target)
            pre_min = float(np.min(pre_values))
            pre_max = float(np.max(pre_values))
            target_min = float(np.min(target_values))
            target_max = float(np.max(target_values))
            target_q99p99 = float(np.percentile(target_values, 99.99))
            pre_canvas = center_pad_with_crop(pre, canvas_shape, crop_box, pre_min)
            target_canvas = center_pad_with_crop(target, canvas_shape, crop_box, pre_min)
            mask_canvas = center_pad_with_crop(mask, canvas_shape, crop_box, 0.0)
            observed_mask_area = int(np.count_nonzero(mask))
            expected_mask_area = int(row.get("mask_area", observed_mask_area))
            if observed_mask_area != expected_mask_area:
                raise ValueError(
                    f"mask area {observed_mask_area} != manifest value {expected_mask_area}"
                )
            source_png, source_info = encode_uint8_rgb(pre_canvas, pre_min, target_q99p99, gamma)
            target_png, target_info = encode_uint8_rgb(target_canvas, pre_min, target_q99p99, gamma)

            source_path = source_dir / f"{case_id}.png"
            target_path = target_dir / f"{case_id}.png"
            mask_path = mask_dir / f"{case_id}.png"
            Image.fromarray(source_png, mode="RGB").save(source_path)
            Image.fromarray(target_png, mode="RGB").save(target_path)
            Image.fromarray((mask_canvas > 0).astype(np.uint8) * 255, mode="L").save(mask_path)

            source_encoding = {
                "encoding": "pec_v3_pre_min_target_q99p99_gamma_uint8_rgb",
                "low_source": "pre_min",
                "high_source": "target_q99p99",
                "z_min": pre_min,
                "z_max": target_q99p99,
                "gamma": gamma,
                **source_info,
            }
            target_encoding = {
                "encoding": "pec_v3_pre_min_target_q99p99_gamma_uint8_rgb",
                "low_source": "pre_min",
                "high_source": "target_q99p99",
                "z_min": pre_min,
                "z_max": target_q99p99,
                "gamma": gamma,
                **target_info,
            }
            new_row = dict(row)
            new_row.update(
                {
                    "source": str(source_path),
                    "target": str(target_path),
                    "mask": str(mask_path),
                    "caption": prompt,
                    "center": patient_center(pid),
                    "pre_min": pre_min,
                    "pre_max": pre_max,
                    "target_min": target_min,
                    "target_max": target_max,
                    "target_q99p99": target_q99p99,
                    "source_encoding": source_encoding,
                    "target_encoding": target_encoding,
                    "pec_v3_encoding": {
                        "version": "pec_v3_shared_high",
                        "source": "pre_min_to_target_q99p99",
                        "target": "pre_min_to_target_q99p99",
                        "gamma": gamma,
                    },
                    "source_slice_jsonl": cfg["source_jsonl"],
                    "selection_policy": {
                        "centers": cfg["centers"],
                        "top_k_tumor_slices_per_patient": cfg["top_k"],
                        "zero_mask_allowed": False,
                    },
                }
            )
            new_rows.append(new_row)
            stat_rows.append(
                {
                    "case_id": case_id,
                    "patient_id": pid,
                    "center": patient_center(pid),
                    "slice_index": slice_index,
                    "peak_phase": peak_phase,
                    "mask_area": float(row.get("mask_area", 0.0)),
                    "pre_min": pre_min,
                    "pre_max": pre_max,
                    "target_min": target_min,
                    "target_max": target_max,
                    "target_q99p99": target_q99p99,
                    "source_clip_high_frac": source_info["clip_high_frac"],
                    "target_clip_high_frac": target_info["clip_high_frac"],
                }
            )
        except Exception as exc:  # noqa: BLE001 - collect per-record failures for audit.
            errors.append(f"{case_id}: {exc}")
    return new_rows, stat_rows, errors


def quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ["min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p01": float(np.percentile(arr, 1)),
        "p05": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p50": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_audit(summary: dict[str, Any]) -> str:
    q = summary["mask_area_quantiles"]
    lines = [
        "# Axial Top-Eight PEC-v3 Shared-High Dataset Audit",
        "",
        f"- Created: `{summary['created_at']}`",
        f"- Source JSONL: `{summary['source_jsonl']}`",
        f"- Output dir: `{summary['out_dir']}`",
        f"- Centers kept: `{', '.join(summary['centers'])}`",
        f"- Selection: tumor slices only, `mask_area > 0`, top `{summary['top_k']}` per patient.",
        f"- Records: `{summary['num_records']}`",
        f"- Patients: `{summary['num_patients']}`",
        f"- Zero-mask records: `{summary['zero_mask_records']}`",
        f"- Records with `mask_area <= 300`: `{summary['mask_area_le_300_records']}` (`{summary['mask_area_le_300_frac']:.4f}`)",
        f"- Per-patient records: min `{summary['per_patient_records']['min']}`, median `{summary['per_patient_records']['median']}`, max `{summary['per_patient_records']['max']}`",
        "",
        "## Center Counts",
        "",
        "| center | patients | records |",
        "|---|---:|---:|",
    ]
    for center in sorted(summary["center_record_counts"]):
        lines.append(
            f"| {center} | {summary['center_patient_counts'].get(center, 0)} | {summary['center_record_counts'][center]} |"
        )
    lines.extend(
        [
            "",
            "## Mask Area Quantiles",
            "",
            "| min | p01 | p05 | p10 | p25 | p50 | p75 | p90 | p95 | p99 | max |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| "
            + " | ".join(
                "NA" if q[key] is None else f"{q[key]:.1f}"
                for key in ["min", "p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99", "max"]
            )
            + " |",
            "",
            "## Interpretation",
            "",
            "This dataset deliberately prioritizes challenge-relevant axial, tumour-rich slices. "
            "It is not intended as a research-balanced cohort.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{args.out_dir} is not empty; pass --overwrite to rebuild")
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "cond_png").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "target_png").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "mask_png").mkdir(parents=True, exist_ok=True)

    centers = {item.strip() for item in args.centers.split(",") if item.strip()}
    stats = json.loads(args.stats_file.read_text(encoding="utf-8"))
    source_rows = read_jsonl(args.source_jsonl)
    selected = select_records(source_rows, centers, args.top_k)
    if args.patient_limit is not None:
        allowed = set(sorted({str(row["patient_id"]) for row in selected})[: args.patient_limit])
        selected = [row for row in selected if str(row["patient_id"]) in allowed]
    if args.record_limit is not None:
        selected = selected[: args.record_limit]
    if not selected:
        raise ValueError("selection produced no records")

    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        by_patient[str(row["patient_id"])].append(row)

    cfg = {
        "mama_root": str(args.mama_root),
        "out_dir": str(args.out_dir),
        "mean": float(stats["mean"]),
        "std": float(stats["std"]),
        "gamma": float(args.gamma),
        "prompt": args.prompt,
        "source_jsonl": str(args.source_jsonl),
        "centers": sorted(centers),
        "top_k": args.top_k,
    }
    tasks = [(pid, rows, cfg) for pid, rows in sorted(by_patient.items())]
    workers = max(1, min(int(args.workers), len(tasks)))
    print(
        "[info] selection summary: "
        f"source_records={len(source_rows)} selected_records={len(selected)} "
        f"patients={len(tasks)} workers={workers} out_dir={args.out_dir}",
        flush=True,
    )

    new_rows: list[dict[str, Any]] = []
    stat_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_patient_task, task) for task in tasks]
        for idx, future in enumerate(as_completed(futures), start=1):
            rows, stats_part, errors_part = future.result()
            new_rows.extend(rows)
            stat_rows.extend(stats_part)
            errors.extend(errors_part)
            if idx % 100 == 0 or idx == len(futures):
                print(f"[info] processed patients {idx}/{len(futures)}; records={len(new_rows)}; errors={len(errors)}", flush=True)

    new_rows = sorted(new_rows, key=lambda row: str(row["case_id"]))
    stat_rows = sorted(stat_rows, key=lambda row: str(row["case_id"]))
    write_jsonl(args.out_dir / "train.jsonl", new_rows)
    write_jsonl(args.out_dir / "metadata.jsonl", new_rows)
    write_jsonl(args.out_dir / "val.jsonl", [])
    write_csv(args.out_dir / "pecv3_stats.csv", stat_rows)
    if errors:
        (args.out_dir / "errors.txt").write_text("\n".join(errors) + "\n", encoding="utf-8")

    areas = [float(row.get("mask_area", 0.0)) for row in new_rows]
    per_patient_counts = Counter(str(row["patient_id"]) for row in new_rows)
    per_counts = list(per_patient_counts.values())
    center_records = Counter(str(row["center"]) for row in new_rows)
    center_patients = Counter(patient_center(pid) for pid in per_patient_counts)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "repo_commit": git_commit(Path(__file__).resolve().parents[1]),
        "command": " ".join(map(str, [Path(__file__).name, *([])])),
        "source_jsonl": str(args.source_jsonl),
        "out_dir": str(args.out_dir),
        "centers": sorted(centers),
        "top_k": args.top_k,
        "workers": workers,
        "gamma": args.gamma,
        "num_source_records": len(source_rows),
        "num_selected_before_export": len(selected),
        "num_records": len(new_rows),
        "num_patients": len(per_patient_counts),
        "center_record_counts": dict(center_records),
        "center_patient_counts": dict(center_patients),
        "zero_mask_records": sum(1 for value in areas if value == 0),
        "mask_area_le_300_records": sum(1 for value in areas if value <= 300),
        "mask_area_le_300_frac": float(sum(1 for value in areas if value <= 300) / max(1, len(areas))),
        "mask_area_quantiles": quantiles(areas),
        "per_patient_records": {
            "min": min(per_counts) if per_counts else None,
            "median": float(np.median(per_counts)) if per_counts else None,
            "max": max(per_counts) if per_counts else None,
        },
        "errors": len(errors),
        "normalization_stats": stats,
    }
    paper_counts = (len(new_rows), len(per_patient_counts))
    expected_counts = (9447, 1184)
    if paper_counts != expected_counts:
        message = f"paper-count mismatch: observed={paper_counts}, expected={expected_counts}"
        if args.strict_paper_counts:
            raise ValueError(message)
        print(f"[warn] {message}")
    (args.out_dir / "dataset_audit.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.out_dir / "dataset_audit.md").write_text(render_audit(summary), encoding="utf-8")

    intensity_window = {
        "encoding": "pec_v3_shared_high_dynamic_per_case_gamma_uint8_rgb",
        "gamma": args.gamma,
        "source_encoding": {
            "encoding": "pec_v3_pre_min_target_q99p99_gamma_uint8_rgb",
            "low_source": "pre_min",
            "high_source": "target_q99p99",
        },
        "target_encoding": {
            "encoding": "pec_v3_pre_min_target_q99p99_gamma_uint8_rgb",
            "low_source": "pre_min",
            "high_source": "target_q99p99",
        },
        "normalization_stats": stats,
    }
    (args.out_dir / "intensity_window.json").write_text(json.dumps(intensity_window, indent=2), encoding="utf-8")

    print(f"[done] wrote train records: {len(new_rows)}")
    print(f"[done] dataset: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

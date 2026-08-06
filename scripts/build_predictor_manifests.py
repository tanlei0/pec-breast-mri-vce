#!/usr/bin/env python3
"""Build the exact PEC predictor MAMA/Yunnan record mixture.

MAMA records are compacted to at most eight tumour and two adjacent slices per
patient and, when necessary, their predictor MHA files are materialized from
the original NIfTI volumes. The public Yunnan patient split is then applied,
and Yunnan train80 is patient-balanced oversampled to a record-level 70:30
MAMA:Yunnan mixture.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mama-jsonl", type=Path, required=True)
    parser.add_argument("--yunnan-jsonl", type=Path, required=True)
    parser.add_argument(
        "--mama-root",
        type=Path,
        help="MAMA-MIA root containing images/ and segmentations/expert/; required when the MAMA JSONL has no MHA paths.",
    )
    parser.add_argument(
        "--stats-file",
        type=Path,
        help="Archived dataset-level z-score JSON; required when materializing MAMA MHA slices.",
    )
    parser.add_argument(
        "--split-json",
        type=Path,
        default=Path("splits/yunnan_predictor_split.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/predictor"))
    parser.add_argument("--mama-ratio", type=float, default=0.70)
    parser.add_argument("--yunnan-ratio", type=float, default=0.30)
    parser.add_argument("--max-tumor-slices", type=int, default=8)
    parser.add_argument("--max-adjacent-slices", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260610)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-path-check", action="store_true")
    parser.add_argument("--strict-paper-counts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"no records in {path}")
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def patient_id(row: dict[str, Any]) -> str:
    value = row.get("patient_id")
    if value:
        return str(value)
    case_id = str(row.get("case_id", ""))
    if "_peak_" in case_id:
        return case_id.split("_peak_", 1)[0]
    return case_id.split("_s", 1)[0]


def slice_index(row: dict[str, Any]) -> int:
    if row.get("slice_index") is not None:
        return int(row["slice_index"])
    case_id = str(row.get("case_id", ""))
    try:
        return int(case_id.rsplit("_s", 1)[1].split("_", 1)[0])
    except (IndexError, ValueError):
        return 0


def is_tumor(row: dict[str, Any]) -> bool:
    return bool(row.get("is_tumor_slice")) or float(row.get("mask_area") or 0) > 0


def choose_diverse_tumor(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return sorted(rows, key=slice_index)
    ordered = sorted(rows, key=slice_index)
    peak = max(rows, key=lambda row: (float(row.get("mask_area") or 0), -abs(slice_index(row))))
    selected = {str(peak["case_id"]): peak}
    slots = max(count - 1, 0)
    if slots:
        indices = [len(ordered) // 2] if slots == 1 else [
            round(index * (len(ordered) - 1) / max(slots - 1, 1)) for index in range(slots)
        ]
        for index in indices:
            selected[str(ordered[index]["case_id"])] = ordered[index]
    if len(selected) < count:
        for row in sorted(rows, key=lambda item: float(item.get("mask_area") or 0), reverse=True):
            selected[str(row["case_id"])] = row
            if len(selected) >= count:
                break
    return sorted(selected.values(), key=slice_index)


def choose_adjacent(
    rows: list[dict[str, Any]],
    count: int,
    tumor_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(rows) <= count:
        return sorted(rows, key=slice_index)
    tumor_indices = [slice_index(row) for row in tumor_rows]
    if not tumor_indices:
        return sorted(rows, key=slice_index)[:count]
    center = (min(tumor_indices) + max(tumor_indices)) / 2
    ranked = sorted(
        rows,
        key=lambda row: (
            min(abs(slice_index(row) - index) for index in tumor_indices),
            abs(slice_index(row) - center),
            slice_index(row),
        ),
    )
    return sorted(ranked[:count], key=slice_index)


def compact_mama(
    rows: list[dict[str, Any]],
    *,
    max_tumor: int,
    max_adjacent: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[patient_id(row)].append(row)
    output: list[dict[str, Any]] = []
    for pid in sorted(grouped):
        patient_rows = grouped[pid]
        tumor = [row for row in patient_rows if is_tumor(row)]
        adjacent = [row for row in patient_rows if not is_tumor(row)]
        selected = choose_diverse_tumor(tumor, max_tumor)
        selected += choose_adjacent(adjacent, max_adjacent, tumor)
        for row in sorted(selected, key=slice_index):
            item = dict(row)
            item.update(
                {
                    "patient_id": pid,
                    "split": "train",
                    "pec_domain": "mama",
                    "pec_split": "mama_train_full8t2a",
                    "pec_training_source": "mama_full_compact_8t2a",
                }
            )
            output.append(item)
    return output


def phase_paths(patient_dir: Path, pid: str) -> dict[int, Path]:
    output: dict[int, Path] = {}
    for path in sorted(patient_dir.glob(f"{pid}_*.nii.gz")):
        try:
            phase = int(path.name.removesuffix(".nii.gz").rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        output[phase] = path
    return output


def read_volume(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    return sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)


def write_mha(array: np.ndarray, path: Path, *, label: bool = False, overwrite: bool = False) -> None:
    if path.is_file() and not overwrite:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    cleaned = (cleaned > 0).astype(np.int16) if label else cleaned.astype(np.float32)
    image = sitk.GetImageFromArray(cleaned)
    image.SetSpacing((1.0, 1.0))
    image.SetOrigin((0.0, 0.0))
    image.SetDirection((1.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(image, str(path))


def materialize_mama_patient(
    pid: str,
    rows: list[dict[str, Any]],
    *,
    mama_root: Path,
    out_dir: Path,
    mean: float,
    std: float,
    overwrite: bool,
) -> list[dict[str, Any]]:
    phases = phase_paths(mama_root / "images" / pid, pid)
    if 0 not in phases:
        raise FileNotFoundError(f"{pid}: pre-contrast phase 0 not found")
    peak_phases = {int(row["peak_phase"]) for row in rows}
    missing = sorted(peak_phases - phases.keys())
    if missing:
        raise FileNotFoundError(f"{pid}: peak phases not found: {missing}")
    pre = read_volume(phases[0])
    peaks = {phase: read_volume(phases[phase]) for phase in peak_phases}
    mask = read_volume(mama_root / "segmentations" / "expert" / f"{pid}.nii.gz")
    for phase, volume in peaks.items():
        if volume.shape != pre.shape:
            raise ValueError(f"{pid}: phase 0 and phase {phase} shapes differ: {pre.shape} != {volume.shape}")
    if mask.shape != pre.shape:
        raise ValueError(f"{pid}: image and mask shapes differ: {pre.shape} != {mask.shape}")
    output: list[dict[str, Any]] = []
    for row in sorted(rows, key=slice_index):
        if int(row.get("slice_axis", 2)) != 2:
            raise ValueError(f"{row['case_id']}: only axial slice_axis=2 is supported")
        index = slice_index(row)
        if not 0 <= index < pre.shape[0]:
            raise IndexError(f"{row['case_id']}: slice {index} outside SITK z-size {pre.shape[0]}")
        peak_phase = int(row["peak_phase"])
        source_slice = np.rot90(pre[index], k=1)
        target_slice = np.rot90(peaks[peak_phase][index], k=1)
        mask_slice = np.rot90(mask[index], k=1)
        source_slice = ((source_slice - mean) / max(std, 1.0e-8)).astype(np.float32)
        target_slice = ((target_slice - mean) / max(std, 1.0e-8)).astype(np.float32)
        case_id = str(row["case_id"])
        input_mha = out_dir / "mha" / "input" / f"{case_id}.mha"
        target_mha = out_dir / "mha" / "ground_truth" / f"{case_id}.mha"
        mask_mha = out_dir / "mha" / "mask" / f"{case_id}.mha"
        write_mha(source_slice, input_mha, overwrite=overwrite)
        write_mha(target_slice, target_mha, overwrite=overwrite)
        write_mha(mask_slice, mask_mha, label=True, overwrite=overwrite)
        item = dict(row)
        item.update(
            {
                "input_mha": str(input_mha.resolve()),
                "target_mha": str(target_mha.resolve()),
                "mask_mha": str(mask_mha.resolve()),
                "spacing": [1.0, 1.0],
                "direction": [1.0, 0.0, 0.0, 1.0],
                "origin": [0.0, 0.0],
                "pec_view": "cdbslice_native_full_slice",
            }
        )
        output.append(item)
    return output


def ensure_mama_mha(
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], bool]:
    if all(row.get("input_mha") and row.get("target_mha") for row in rows):
        return rows, False
    if args.dry_run:
        print("[info] dry-run: MAMA MHA materialization would be required")
        return rows, True
    if args.mama_root is None or args.stats_file is None:
        raise ValueError(
            "the MAMA JSONL has no input_mha/target_mha; pass --mama-root and --stats-file to materialize them"
        )
    stats = json.loads(args.stats_file.read_text(encoding="utf-8"))
    mean, std = float(stats["mean"]), float(stats["std"])
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[patient_id(row)].append(row)
    output: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(
                materialize_mama_patient,
                pid,
                patient_rows,
                mama_root=args.mama_root,
                out_dir=args.out_dir / "mama",
                mean=mean,
                std=std,
                overwrite=args.overwrite,
            ): pid
            for pid, patient_rows in grouped.items()
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            output.extend(future.result())
            if completed % 50 == 0 or completed == len(futures):
                print(f"[info] materialized MAMA {completed}/{len(futures)} patients", flush=True)
    output.sort(key=lambda row: (patient_id(row), slice_index(row)))
    return output, True


def oversample_patient_balanced(
    rows: list[dict[str, Any]],
    *,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[patient_id(row)].append(row)
    if not grouped:
        raise ValueError("Yunnan train split is empty")
    for patient_rows in grouped.values():
        patient_rows.sort(key=lambda row: (slice_index(row), str(row.get("case_id", ""))))
    rng = random.Random(seed)
    patient_ids = sorted(grouped)
    counters: Counter[str] = Counter()
    output: list[dict[str, Any]] = []
    cycle = 0
    while len(output) < target_count:
        order = list(patient_ids)
        rng.shuffle(order)
        for pid in order:
            source = grouped[pid][counters[pid] % len(grouped[pid])]
            item = dict(source)
            item.update(
                {
                    "case_id": f"{source['case_id']}_os{counters[pid]:03d}",
                    "patient_id": pid,
                    "split": "train",
                    "pec_domain": "yunnan",
                    "pec_split": "yunnan_train80",
                    "pec_training_source": "yunnan_train80_oversampled_7to3",
                    "oversampled_from_case_id": str(source["case_id"]),
                    "oversample_index": int(counters[pid]),
                    "oversample_cycle": cycle,
                }
            )
            output.append(item)
            counters[pid] += 1
            if len(output) >= target_count:
                break
        cycle += 1
    return output


def validate_records(
    rows: list[dict[str, Any]],
    *,
    label: str,
    check_paths: bool,
    require_mha: bool = True,
) -> None:
    required = ("case_id", "input_mha", "target_mha") if require_mha else ("case_id",)
    seen: set[str] = set()
    for index, row in enumerate(rows):
        missing = [key for key in required if not row.get(key)]
        if missing:
            raise KeyError(f"{label}[{index}] missing {missing}")
        case_id = str(row["case_id"])
        if case_id in seen:
            raise ValueError(f"{label}: duplicate case_id before oversampling: {case_id}")
        seen.add(case_id)
        if check_paths and require_mha:
            for key in ("input_mha", "target_mha"):
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(f"{label} {case_id}: missing {key}={row[key]}")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": len(rows),
        "patients": len({patient_id(row) for row in rows}),
        "tumor_records": sum(is_tumor(row) for row in rows),
    }


def main() -> int:
    args = parse_args()
    if args.mama_ratio <= 0 or args.yunnan_ratio <= 0:
        raise ValueError("MAMA and Yunnan ratios must be positive")
    if abs(args.mama_ratio + args.yunnan_ratio - 1.0) > 1e-6:
        raise ValueError("MAMA and Yunnan ratios must sum to one")

    targets = [
        args.out_dir / "train.jsonl",
        args.out_dir / "yunnan_val20_multislice.jsonl",
        args.out_dir / "mama_train_full8t2a.jsonl",
        args.out_dir / "yunnan_train80_base.jsonl",
        args.out_dir / "build_summary.json",
    ]
    existing = [path for path in targets if path.exists()]
    if existing and not args.overwrite and not args.dry_run:
        raise FileExistsError(f"output files exist; pass --overwrite: {existing}")

    mama_source = read_jsonl(args.mama_jsonl)
    yunnan_all = read_jsonl(args.yunnan_jsonl)
    split = json.loads(args.split_json.read_text(encoding="utf-8"))
    train_ids = set(map(str, split["train_patient_ids"]))
    val_ids = set(map(str, split["validation_patient_ids"]))
    if train_ids & val_ids:
        raise ValueError("Yunnan train/validation patient IDs overlap")

    observed_yunnan = {patient_id(row) for row in yunnan_all}
    missing_patients = sorted((train_ids | val_ids) - observed_yunnan)
    if missing_patients:
        raise ValueError(f"Yunnan JSONL is missing split patients: {missing_patients}")

    mama = compact_mama(
        mama_source,
        max_tumor=args.max_tumor_slices,
        max_adjacent=args.max_adjacent_slices,
    )
    mama, mama_materialized = ensure_mama_mha(mama, args=args)
    yunnan_train_base = [dict(row, patient_id=patient_id(row)) for row in yunnan_all if patient_id(row) in train_ids]
    yunnan_val = [
        dict(
            row,
            patient_id=patient_id(row),
            split="val",
            pec_domain="yunnan",
            pec_split="yunnan_val20",
            pec_training_source="yunnan_multislice_resize512_fullslice",
        )
        for row in yunnan_all
        if patient_id(row) in val_ids
    ]
    validate_records(
        mama,
        label="MAMA",
        check_paths=not args.skip_path_check,
        require_mha=not (args.dry_run and mama_materialized),
    )
    validate_records(yunnan_train_base, label="Yunnan train80", check_paths=not args.skip_path_check)
    validate_records(yunnan_val, label="Yunnan val20", check_paths=not args.skip_path_check)

    yunnan_target = round(len(mama) * args.yunnan_ratio / args.mama_ratio)
    yunnan_train = oversample_patient_balanced(yunnan_train_base, target_count=yunnan_target, seed=args.seed)
    train = mama + yunnan_train
    summary = {
        "seed": args.seed,
        "contract": "full MAMA compact 8+2 plus patient-balanced Yunnan train80 oversampling",
        "mama_mha_materialized": mama_materialized,
        "ratios": {"mama": args.mama_ratio, "yunnan": args.yunnan_ratio},
        "counts": {
            "mama_train": summarize(mama),
            "yunnan_train_base": summarize(yunnan_train_base),
            "yunnan_train_oversampled": summarize(yunnan_train),
            "yunnan_validation": summarize(yunnan_val),
            "train_total": summarize(train),
        },
        "actual_fraction": {
            "mama": len(mama) / len(train),
            "yunnan": len(yunnan_train) / len(train),
        },
        "outputs": {
            "train": str((args.out_dir / "train.jsonl").resolve()),
            "validation": str((args.out_dir / "yunnan_val20_multislice.jsonl").resolve()),
        },
    }
    paper_counts = (len(mama), len(yunnan_train_base), len(yunnan_train), len(yunnan_val), len(train))
    expected = (13899, 798, 5957, 199, 19856)
    if paper_counts != expected:
        message = f"paper-count mismatch: observed={paper_counts}, expected={expected}"
        if args.strict_paper_counts:
            raise ValueError(message)
        print(f"[warn] {message}")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.dry_run:
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(targets[0], train)
    write_jsonl(targets[1], yunnan_val)
    write_jsonl(targets[2], mama)
    write_jsonl(targets[3], yunnan_train_base)
    targets[4].write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Convert the 100 numbered Yunnan Zenodo archives to a MAMA-like layout.

The source archives contain P0--P5, a provided tumour annotation (GT), and a
whole-breast mask. Peak phase is reconstructed as the post-contrast phase with
the highest mean intensity inside GT; ties select the earlier phase. The
released non-image phase table is used as an exact verification contract.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MEMBERS = {
    *(f"P{phase}.nii.gz" for phase in range(6)),
    "GT.nii.gz",
    "Breast_mask.nii.gz",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing the downloaded 1.zip through 100.zip files.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--phase-mapping",
        type=Path,
        default=REPO_ROOT / "metadata" / "yunnan_phase_mapping.csv",
        help="Released phase table used to verify the reconstructed peak phase.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test only: process the first N archives.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Rebuild reports from an already converted output tree.",
    )
    return parser.parse_args()


def archive_number(path: Path) -> int:
    try:
        return int(path.stem)
    except ValueError:
        return 10**9


def member_inventory(zf: zipfile.ZipFile) -> dict[str, str]:
    output: dict[str, str] = {}
    for member in zf.namelist():
        if member.endswith("/"):
            continue
        basename = Path(member).name
        if basename in output:
            raise ValueError(
                f"{zf.filename}: duplicate archive basename {basename!r}: "
                f"{output[basename]!r} and {member!r}"
            )
        output[basename] = member
    missing = sorted(REQUIRED_MEMBERS - output.keys())
    if missing:
        raise FileNotFoundError(f"{zf.filename}: missing archive members {missing}")
    return output


def extract_member(zf: zipfile.ZipFile, member: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)


def determine_slice_axis(shape: tuple[int, ...], spacing: tuple[float, ...]) -> int:
    if len(shape) != 3:
        raise ValueError(f"expected a 3-D volume, got {shape}")
    size_counts = Counter(shape)
    unique_axes = [axis for axis, size in enumerate(shape) if size_counts[size] == 1]
    if len(unique_axes) == 1:
        return unique_axes[0]
    return int(np.argmax(spacing[:3]))


def mask_bbox(mask: np.ndarray) -> dict[str, int] | None:
    coordinates = np.argwhere(mask)
    if not coordinates.size:
        return None
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    return {
        "x_min": int(lower[0]),
        "x_max": int(upper[0]),
        "y_min": int(lower[1]),
        "y_max": int(upper[1]),
        "z_min": int(lower[2]),
        "z_max": int(upper[2]),
    }


def validate_geometry(
    reference: nib.spatialimages.SpatialImage,
    other: nib.spatialimages.SpatialImage,
    label: str,
) -> None:
    if tuple(reference.shape) != tuple(other.shape):
        raise ValueError(f"{label}: shape mismatch {reference.shape} != {other.shape}")
    if not np.allclose(reference.affine, other.affine, rtol=1e-5, atol=1e-4):
        raise ValueError(f"{label}: affine mismatch")
    if not np.allclose(
        reference.header.get_zooms()[:3], other.header.get_zooms()[:3], rtol=1e-5, atol=1e-5
    ):
        raise ValueError(f"{label}: voxel-spacing mismatch")


def inspect_case(patient_id: str, output_dir: Path, source_zip: Path) -> dict[str, Any]:
    segmentation_path = output_dir / "segmentations" / "expert" / f"{patient_id}.nii.gz"
    image_dir = output_dir / "images" / patient_id
    segmentation_image = nib.load(str(segmentation_path))
    segmentation = segmentation_image.get_fdata(dtype=np.float32) > 0
    breast_mask_image = nib.load(str(output_dir / "breast_masks" / f"{patient_id}.nii.gz"))
    validate_geometry(segmentation_image, breast_mask_image, f"{patient_id} GT/breast mask")
    breast_mask = breast_mask_image.get_fdata(dtype=np.float32) > 0
    if not breast_mask.any():
        raise ValueError(f"{patient_id}: breast mask is empty")
    spacing = tuple(float(value) for value in segmentation_image.header.get_zooms()[:3])
    slice_axis = determine_slice_axis(tuple(segmentation.shape), spacing)
    reduction_axes = tuple(axis for axis in range(3) if axis != slice_axis)
    areas = np.sum(segmentation, axis=reduction_axes)

    phase_means: dict[int, float] = {}
    phase_shapes: dict[int, list[int]] = {}
    for phase in range(6):
        image = nib.load(str(image_dir / f"{patient_id}_{phase:04d}.nii.gz"))
        validate_geometry(segmentation_image, image, f"{patient_id} phase {phase}/GT")
        array = image.get_fdata(dtype=np.float32)
        phase_shapes[phase] = list(map(int, array.shape))
        values = array[segmentation]
        phase_means[phase] = float(np.mean(values)) if values.size else float("nan")

    finite_post = [phase for phase in range(1, 6) if np.isfinite(phase_means[phase])]
    if not finite_post:
        raise ValueError(f"{patient_id}: no finite post-contrast tumour intensity")
    peak_phase = max(finite_post, key=lambda phase: (phase_means[phase], -phase))
    return {
        "patient_id": patient_id,
        "source_zip": source_zip.name,
        "shape": list(map(int, segmentation.shape)),
        "spacing": list(map(float, spacing)),
        "slice_axis": int(slice_axis),
        "selected_slice": int(np.argmax(areas)),
        "tumor_voxels": int(segmentation.sum()),
        "tumor_slice_count": int(np.count_nonzero(areas)),
        "pre_contrast_phase": 0,
        "peak_enhancement_phase": int(peak_phase),
        "peak_mean_intensity": phase_means[peak_phase],
        "phase_intensities": phase_means,
        "phase_shapes": phase_shapes,
        "breast_coordinates": mask_bbox(segmentation),
    }


def write_patient_info(row: dict[str, Any], output_dir: Path) -> None:
    patient_id = str(row["patient_id"])
    payload = {
        "patient_id": patient_id,
        "clinical_data": {},
        "primary_lesion": {"breast_coordinates": row["breast_coordinates"]},
        "imaging_data": {
            "dataset": "Breast_Cancer_DCE-MRI_Data",
            "site": "Yunnan",
            "num_phases": 6,
            "phase_files": [f"{patient_id}_{phase:04d}.nii.gz" for phase in range(6)],
            "spacing": row["spacing"],
            "source_zip": row["source_zip"],
        },
    }
    destination = output_dir / "patient_info_files" / f"{patient_id}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_phase_mapping(path: Path) -> dict[str, tuple[int, int]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"patient_id", "pre_contrast_phase", "peak_enhancement_phase"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{path}: expected columns {sorted(required)}")
    mapping: dict[str, tuple[int, int]] = {}
    for row in rows:
        patient_id = str(row["patient_id"])
        if patient_id in mapping:
            raise ValueError(f"{path}: duplicate patient_id {patient_id}")
        phases = (int(row["pre_contrast_phase"]), int(row["peak_enhancement_phase"]))
        if phases[0] != 0 or phases[1] not in range(1, 6):
            raise ValueError(f"{path}: invalid phase mapping for {patient_id}: {phases}")
        mapping[patient_id] = phases
    return mapping


def verify_phase_mapping(rows: list[dict[str, Any]], mapping_path: Path) -> None:
    expected = load_phase_mapping(mapping_path)
    mismatches = []
    for row in rows:
        patient_id = str(row["patient_id"])
        observed = (int(row["pre_contrast_phase"]), int(row["peak_enhancement_phase"]))
        if patient_id not in expected or observed != expected[patient_id]:
            mismatches.append((patient_id, expected.get(patient_id), observed))
    if mismatches:
        raise ValueError(f"phase mapping mismatch; first entries: {mismatches[:10]}")


def write_report(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fieldnames = [
        "patient_id",
        "source_zip",
        "shape",
        "spacing",
        "slice_axis",
        "selected_slice",
        "tumor_voxels",
        "tumor_slice_count",
        "pre_contrast_phase",
        "peak_enhancement_phase",
        "peak_mean_intensity",
        "phase_intensities",
    ]
    with (output_dir / "report.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **{key: row[key] for key in fieldnames[:2]},
                    "shape": "x".join(map(str, row["shape"])),
                    "spacing": "x".join(f"{value:.6g}" for value in row["spacing"]),
                    **{key: row[key] for key in fieldnames[4:10]},
                    "peak_mean_intensity": row["peak_mean_intensity"],
                    "phase_intensities": "; ".join(
                        f"Phase {phase}: {value:.4g}"
                        for phase, value in sorted(row["phase_intensities"].items())
                    ),
                }
            )


def write_summary(rows: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> None:
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_record": "https://zenodo.org/records/8068383",
        "source_license": "CC BY 4.0",
        "source_dir": str(args.source_dir),
        "output_dir": str(args.output_dir),
        "patients": len(rows),
        "layout": {
            "images": "images/<patient_id>/<patient_id>_000<phase>.nii.gz",
            "provided_tumour_annotation": "segmentations/expert/<patient_id>.nii.gz",
            "whole_breast_annotation": "breast_masks/<patient_id>.nii.gz",
            "patient_info": "patient_info_files/<patient_id>.json",
        },
        "peak_phase_rule": "argmax over P1..P5 of mean intensity inside GT; earliest phase wins ties",
        "peak_phase_counts": dict(sorted(Counter(str(row["peak_enhancement_phase"]) for row in rows).items())),
        "notes": [
            "The source archives are left unchanged.",
            "GT.nii.gz is described by the source as a breast tumour annotation.",
            "Clinical and scanner metadata are not included in the archives.",
            "Case 64 contains an extra P8.nii.gz; the six-phase P0--P5 task ignores it.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.source_dir = args.source_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.phase_mapping = args.phase_mapping.expanduser().resolve()
    if not args.source_dir.is_dir():
        raise FileNotFoundError(args.source_dir)
    if not args.phase_mapping.is_file():
        raise FileNotFoundError(args.phase_mapping)
    if args.limit is not None and not 1 <= args.limit <= 100:
        raise ValueError("--limit must be between 1 and 100")
    if args.overwrite and args.no_extract:
        raise ValueError("--overwrite and --no-extract are mutually exclusive")

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        if args.overwrite:
            shutil.rmtree(args.output_dir)
        elif not args.no_extract:
            raise FileExistsError(f"{args.output_dir} is not empty; pass --overwrite or --no-extract")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    candidates = list(args.source_dir.glob("*.zip"))
    archives_by_number: dict[int, Path] = {}
    for archive in candidates:
        number = archive_number(archive)
        if number in archives_by_number:
            raise ValueError(f"duplicate archive number {number}: {archives_by_number[number]} and {archive}")
        archives_by_number[number] = archive
    expected_numbers = set(range(1, (args.limit or 100) + 1))
    missing = sorted(expected_numbers - archives_by_number.keys())
    if missing:
        raise FileNotFoundError(f"missing numbered archives: {missing[:20]}")
    if args.limit is None:
        unexpected = sorted(archives_by_number.keys() - expected_numbers)
        if unexpected:
            raise ValueError(f"unexpected numbered archives: {unexpected[:20]}")
    archives = [archives_by_number[number] for number in sorted(expected_numbers)]

    rows: list[dict[str, Any]] = []
    for completed, archive in enumerate(archives, start=1):
        case_number = archive_number(archive)
        if not 1 <= case_number <= 100:
            raise ValueError(f"unexpected archive name: {archive.name}")
        patient_id = f"YUNNAN_{case_number:03d}"
        if not args.no_extract:
            with zipfile.ZipFile(archive) as zf:
                members = member_inventory(zf)
                for phase in range(6):
                    extract_member(
                        zf,
                        members[f"P{phase}.nii.gz"],
                        args.output_dir / "images" / patient_id / f"{patient_id}_{phase:04d}.nii.gz",
                    )
                extract_member(
                    zf,
                    members["GT.nii.gz"],
                    args.output_dir / "segmentations" / "expert" / f"{patient_id}.nii.gz",
                )
                extract_member(
                    zf,
                    members["Breast_mask.nii.gz"],
                    args.output_dir / "breast_masks" / f"{patient_id}.nii.gz",
                )
        row = inspect_case(patient_id, args.output_dir, archive)
        rows.append(row)
        write_patient_info(row, args.output_dir)
        if completed % 10 == 0 or completed == len(archives):
            print(f"[info] converted {completed}/{len(archives)} cases", flush=True)

    verify_phase_mapping(rows, args.phase_mapping)
    write_report(rows, args.output_dir)
    write_summary(rows, args.output_dir, args)
    print(f"[done] verified phase mapping and wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Encode source MHA slices with predicted PEC highs and write inference JSONL."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pec_predictor.io import finite_values, read_jsonl, read_mha  # noqa: E402


DEFAULT_PROMPT = "synthetic post-contrast breast DCE-MRI slice, same anatomy, z-score normalized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-jsonl", type=Path, required=True)
    parser.add_argument("--predictions-csv", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--target-name", default="q99p99")
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--retain-evaluation-fields",
        action="store_true",
        help="Keep target/mask fields in the output JSONL for optional development evaluation.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_highs(path: Path | None, target_name: str) -> dict[str, float]:
    if path is None:
        return {}
    columns = [f"{target_name}_pred_high", "pec_pred_high", "pred_high", "q99p99_pred_high"]
    output: dict[str, float] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            case_id = str(row.get("case_id") or "").strip()
            if not case_id:
                continue
            for column in columns:
                if row.get(column) not in (None, ""):
                    output[case_id] = float(row[column])
                    break
            else:
                raise KeyError(f"{path}: no predicted-high column among {columns}")
    if not output:
        raise ValueError(f"no predictions read from {path}")
    return output


def canvas_for_record(array: np.ndarray, record: dict[str, Any], low: float) -> np.ndarray:
    shape = tuple(int(value) for value in record.get("canvas_shape", array.shape))
    if array.shape == shape:
        return array.astype(np.float32)
    crop = record.get("crop_box")
    if not isinstance(crop, dict):
        raise ValueError(f"{record.get('case_id')}: array {array.shape} differs from canvas {shape} without crop_box")
    x0, y0, x1, y1 = (int(crop[key]) for key in ("x0", "y0", "x1", "y1"))
    expected = (y1 - y0, x1 - x0)
    if array.shape != expected:
        raise ValueError(
            f"{record.get('case_id')}: MHA shape {array.shape} does not match crop_box extent {expected}"
        )
    canvas = np.full(shape, low, dtype=np.float32)
    canvas[y0:y1, x0:x1] = array
    return canvas


def encode(array: np.ndarray, *, low: float, high: float, gamma: float) -> np.ndarray:
    if not np.isfinite(high):
        raise ValueError(f"non-finite predicted high: {high}")
    high = max(float(high), float(low) + 1e-6)
    scaled = np.clip((array.astype(np.float32) - low) / (high - low), 0.0, 1.0)
    if gamma > 0:
        scaled = np.power(scaled, 1.0 / gamma)
    gray = np.clip(np.rint(scaled * 255.0), 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    records = read_jsonl(args.metadata_jsonl)
    if args.limit is not None:
        records = records[: args.limit]
    highs = load_highs(args.predictions_csv, args.target_name)
    output_jsonl = args.out_dir / "val.jsonl"
    if output_jsonl.exists() and not args.overwrite:
        raise FileExistsError(f"{output_jsonl} exists; pass --overwrite")
    source_dir = args.out_dir / "source_png"
    source_dir.mkdir(parents=True, exist_ok=True)

    output: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        case_id = str(record.get("case_id") or index)
        if not record.get("input_mha"):
            raise KeyError(f"{case_id}: input_mha is required")
        pre, _ = read_mha(record["input_mha"])
        if pre.ndim != 2:
            raise ValueError(f"{case_id}: expected a 2-D source MHA, got {pre.shape}")
        low = float(np.min(finite_values(pre)))
        record_high = record.get("pec_pred_high")
        if case_id in highs:
            high = float(highs[case_id])
        elif record_high is not None:
            high = float(record_high)
        else:
            raise KeyError(f"{case_id}: no predicted PEC high in CSV or metadata")
        high = max(high, low + 1e-6)
        canvas = canvas_for_record(pre, record, low)
        source_path = source_dir / f"{case_id}.png"
        if source_path.exists() and not args.overwrite:
            raise FileExistsError(f"{source_path} exists; pass --overwrite")
        Image.fromarray(encode(canvas, low=low, high=high, gamma=args.gamma), mode="RGB").save(source_path)
        item = dict(record)
        if not args.retain_evaluation_fields:
            for key in (
                "target",
                "target_mha",
                "target_encoding",
                "mask",
                "mask_mha",
                "mask_area",
                "is_tumor_slice",
            ):
                item.pop(key, None)
        item.update(
            {
                "case_id": case_id,
                "source": str(source_path.resolve()),
                "caption": str(record.get("caption") or args.prompt),
                "pre_min": low,
                "pec_pred_high": high,
                "original_shape": list(map(int, record.get("original_shape", pre.shape))),
                "canvas_shape": list(map(int, record.get("canvas_shape", canvas.shape))),
                "source_encoding": {
                    "encoding": "pec_v3_shared_predicted_high_gamma_uint8_rgb",
                    "low_source": "pre_min",
                    "high_source": f"pec_{args.target_name}_pred",
                    "z_min": low,
                    "z_max": high,
                    "gamma": args.gamma,
                },
                "pec_inference": {
                    "source_only": True,
                    "target_used_for_encoding": False,
                    "decode_with_same_coordinate": True,
                },
            }
        )
        output.append(item)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_jsonl, output)
    (args.out_dir / "encoding.json").write_text(
        json.dumps(
            {
                "records": len(output),
                "encoding": "pec_v3_shared_predicted_high_gamma_uint8_rgb",
                "low_source": "pre_min",
                "high_source": f"pec_{args.target_name}_pred",
                "gamma": args.gamma,
                "metadata_jsonl": str(args.metadata_jsonl.resolve()),
                "predictions_csv": str(args.predictions_csv.resolve()) if args.predictions_csv else None,
                "evaluation_fields_retained": bool(args.retain_evaluation_fields),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[done] wrote {len(output)} PEC source records to {output_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

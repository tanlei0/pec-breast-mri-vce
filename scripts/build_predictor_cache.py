#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pec_predictor.io import ensure_dir, load_config, read_jsonl, read_mha, write_json  # noqa: E402
from pec_predictor.tokenization import build_token_specs, compute_targets, tokenize_pre_image  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build PEC predictor token cache from MAMA JSONL files.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-val", type=int, default=None)
    return parser.parse_args()


def build_split_cache(
    *,
    split: str,
    records: list[dict[str, Any]],
    config: dict[str, Any],
    out_path: Path,
) -> dict[str, Any]:
    data_cfg = config["data"]
    case_ids: list[str] = []
    stat_type_rows: list[np.ndarray] = []
    level_rows: list[np.ndarray] = []
    value_rows: list[np.ndarray] = []
    label_rows: list[np.ndarray] = []
    high_rows: list[np.ndarray] = []
    range_rows: list[np.ndarray] = []
    pre_min_rows: list[float] = []

    for idx, record in enumerate(records, start=1):
        case_id = str(record.get(data_cfg.get("case_id_column", "case_id"), idx))
        pre, _ = read_mha(record[data_cfg["input_mha_column"]])
        target, _ = read_mha(record[data_cfg["target_mha_column"]])
        stat_type_ids, levels, values, _ = tokenize_pre_image(pre, config)
        labels_log, highs, ranges, pre_min = compute_targets(pre, target, config)
        case_ids.append(case_id)
        stat_type_rows.append(stat_type_ids)
        level_rows.append(levels)
        value_rows.append(values)
        label_rows.append(labels_log)
        high_rows.append(highs)
        range_rows.append(ranges)
        pre_min_rows.append(pre_min)
        if idx % 100 == 0 or idx == len(records):
            print(f"[{split}] cached {idx}/{len(records)}", flush=True)

    stat_type_arr = np.stack(stat_type_rows, axis=0).astype(np.int64)
    level_arr = np.stack(level_rows, axis=0).astype(np.float32)
    value_arr = np.stack(value_rows, axis=0).astype(np.float32)
    label_arr = np.stack(label_rows, axis=0).astype(np.float32)
    high_arr = np.stack(high_rows, axis=0).astype(np.float32)
    range_arr = np.stack(range_rows, axis=0).astype(np.float32)
    pre_min_arr = np.asarray(pre_min_rows, dtype=np.float32)
    case_id_arr = np.asarray(case_ids, dtype=str)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        case_ids=case_id_arr,
        stat_type_ids=stat_type_arr,
        levels=level_arr,
        values=value_arr,
        labels_log=label_arr,
        target_highs=high_arr,
        target_ranges=range_arr,
        pre_min=pre_min_arr,
    )
    return {
        "split": split,
        "records": len(records),
        "cache_path": str(out_path),
        "tokens_per_case": int(value_arr.shape[1]),
        "value_mean": float(np.mean(value_arr)),
        "value_std": float(np.std(value_arr)),
        "value_min": float(np.min(value_arr)),
        "value_max": float(np.max(value_arr)),
        "label_log_mean": [float(x) for x in np.mean(label_arr, axis=0)],
        "label_log_std": [float(x) for x in np.std(label_arr, axis=0)],
        "target_high_mean": [float(x) for x in np.mean(high_arr, axis=0)],
        "target_high_std": [float(x) for x in np.std(high_arr, axis=0)],
    }


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    cache_dir = Path(config["data"]["cache_dir"])
    if cache_dir.exists() and args.overwrite:
        shutil.rmtree(cache_dir)
    ensure_dir(cache_dir)

    train_records = read_jsonl(config["data"]["train_jsonl"])
    val_records = read_jsonl(config["data"]["val_jsonl"])
    if args.limit_train is not None:
        train_records = train_records[: args.limit_train]
    if args.limit_val is not None:
        val_records = val_records[: args.limit_val]

    specs = build_token_specs(config)
    token_specs = [
        {
            "index": idx,
            "stat_type": spec.stat_type,
            "level": float(spec.level),
            "description": spec.description,
        }
        for idx, spec in enumerate(specs)
    ]
    write_json(cache_dir / "token_specs.json", {"token_specs": token_specs})

    train_summary = build_split_cache(
        split="train",
        records=train_records,
        config=config,
        out_path=cache_dir / "train.npz",
    )
    val_summary = build_split_cache(
        split="val",
        records=val_records,
        config=config,
        out_path=cache_dir / "val.npz",
    )

    train_values = np.load(cache_dir / "train.npz")["values"].astype(np.float64)
    normalization = {
        "value_mean": [float(x) for x in np.mean(train_values, axis=0)],
        "value_std": [float(max(x, 1.0e-6)) for x in np.std(train_values, axis=0)],
        "global_value_mean": float(np.mean(train_values)),
        "global_value_std": float(np.std(train_values)),
        "source": "train_split_raw_token_values_per_token_index",
    }
    write_json(cache_dir / "normalization.json", normalization)

    summary = {
        "config": str(args.config.resolve()),
        "target_names": config["target"]["names"],
        "main_target": config["target"]["main_name"],
        "token_count": len(specs),
        "train": train_summary,
        "val": val_summary,
        "normalization": normalization,
    }
    write_json(cache_dir / "cache_summary.json", summary)
    print(f"[done] wrote cache summary: {cache_dir / 'cache_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

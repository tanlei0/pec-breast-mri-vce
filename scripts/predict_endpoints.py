#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pec_predictor.io import finite_values, load_config, read_jsonl, read_mha, resolve_normalization, write_json  # noqa: E402
from pec_predictor.model import build_model  # noqa: E402
from pec_predictor.tokenization import compute_targets, tokenize_pre_image  # noqa: E402


class PECJsonlDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        config: dict[str, Any],
        value_mean: np.ndarray,
        value_std: np.ndarray,
        use_targets: bool = True,
    ) -> None:
        self.rows: list[dict[str, Any]] = []
        data_cfg = config["data"]
        case_col = data_cfg.get("case_id_column", "case_id")
        input_col = data_cfg["input_mha_column"]
        target_col = data_cfg.get("target_mha_column", "target_mha")
        std = np.maximum(np.asarray(value_std, dtype=np.float32), 1.0e-6)
        mean = np.asarray(value_mean, dtype=np.float32)

        for idx, record in enumerate(records, start=1):
            case_id = str(record.get(case_col, idx))
            pre, _ = read_mha(record[input_col])
            stat_type_ids, levels, values, _ = tokenize_pre_image(pre, config)
            values = ((values.astype(np.float32) - mean) / std).astype(np.float32)
            pre_min = float(np.min(finite_values(pre)))

            labels_log = None
            target_highs = None
            target_ranges = None
            if use_targets and record.get(target_col):
                target, _ = read_mha(record[target_col])
                labels_log, target_highs, target_ranges, pre_min_from_target = compute_targets(pre, target, config)
                pre_min = float(pre_min_from_target)

            self.rows.append(
                {
                    "case_id": case_id,
                    "stat_type_ids": stat_type_ids.astype(np.int64),
                    "levels": levels.astype(np.float32),
                    "values": values.astype(np.float32),
                    "pre_min": pre_min,
                    "labels_log": labels_log,
                    "target_highs": target_highs,
                    "target_ranges": target_ranges,
                }
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        item = {
            "case_id": row["case_id"],
            "stat_type_ids": torch.from_numpy(row["stat_type_ids"]),
            "levels": torch.from_numpy(row["levels"]),
            "values": torch.from_numpy(row["values"]),
            "pre_min": torch.tensor(row["pre_min"], dtype=torch.float32),
        }
        if row["target_highs"] is not None:
            item["labels_log"] = torch.from_numpy(row["labels_log"])
            item["target_highs"] = torch.from_numpy(row["target_highs"])
            item["target_ranges"] = torch.from_numpy(row["target_ranges"])
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict PEC high bounds for an arbitrary JSONL with a trained predictor.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--normalization",
        type=Path,
        default=None,
        help="Optional normalization.json. Defaults to a checkpoint sibling, checkpoint metadata, then config cache.",
    )
    parser.add_argument("--metadata-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Ignore target paths even if the input JSONL contains them; use this for deployment inference.",
    )
    return parser.parse_args()


def resolve_device(config: dict[str, Any], override: str | None) -> torch.device:
    wanted = override or str(config["training"].get("device", "cuda"))
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        wanted = "cpu"
    return torch.device(wanted)


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "case_id": [item["case_id"] for item in batch],
        "stat_type_ids": torch.stack([item["stat_type_ids"] for item in batch], dim=0),
        "levels": torch.stack([item["levels"] for item in batch], dim=0),
        "values": torch.stack([item["values"] for item in batch], dim=0),
        "pre_min": torch.stack([item["pre_min"] for item in batch], dim=0),
    }
    if "target_highs" in batch[0]:
        out["labels_log"] = torch.stack([item["labels_log"] for item in batch], dim=0)
        out["target_highs"] = torch.stack([item["target_highs"] for item in batch], dim=0)
        out["target_ranges"] = torch.stack([item["target_ranges"] for item in batch], dim=0)
    return out


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"case_id": batch["case_id"]}
    for key, value in batch.items():
        if key == "case_id":
            continue
        out[key] = value.to(device, non_blocking=True)
    return out


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, target_names: list[str], device: torch.device) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    pred_highs: list[np.ndarray] = []
    gt_highs: list[np.ndarray] = []
    pred_logs: list[np.ndarray] = []
    gt_logs: list[np.ndarray] = []
    pre_mins: list[np.ndarray] = []

    for batch in loader:
        case_ids = batch["case_id"]
        has_target = "target_highs" in batch
        batch = batch_to_device(batch, device)
        pred_log = model(batch["stat_type_ids"], batch["levels"], batch["values"])
        pre_min = batch["pre_min"].detach().cpu().numpy()
        pred_log_np = pred_log.detach().cpu().numpy()
        pred_range = np.exp(pred_log_np)
        pred_high = pre_min[:, None] + pred_range

        if has_target:
            gt_high = batch["target_highs"].detach().cpu().numpy()
            gt_log = batch["labels_log"].detach().cpu().numpy()
            gt_highs.append(gt_high)
            gt_logs.append(gt_log)
        else:
            gt_high = None
            gt_log = None

        pred_highs.append(pred_high)
        pred_logs.append(pred_log_np)
        pre_mins.append(pre_min)

        for i, case_id in enumerate(case_ids):
            row: dict[str, Any] = {"case_id": str(case_id), "pre_min": float(pre_min[i])}
            for j, name in enumerate(target_names):
                row[f"{name}_pred_log_range"] = float(pred_log_np[i, j])
                row[f"{name}_pred_high"] = float(pred_high[i, j])
                if gt_high is not None and gt_log is not None:
                    row[f"{name}_gt_log_range"] = float(gt_log[i, j])
                    row[f"{name}_gt_high"] = float(gt_high[i, j])
                    row[f"{name}_high_error"] = float(pred_high[i, j] - gt_high[i, j])
                    row[f"{name}_abs_high_error"] = float(abs(pred_high[i, j] - gt_high[i, j]))
            rows.append(row)

    arrays: dict[str, np.ndarray] = {
        "pred_high": np.concatenate(pred_highs, axis=0),
        "pred_log": np.concatenate(pred_logs, axis=0),
        "pre_min": np.concatenate(pre_mins, axis=0),
    }
    if gt_highs:
        arrays["gt_high"] = np.concatenate(gt_highs, axis=0)
        arrays["gt_log"] = np.concatenate(gt_logs, axis=0)
    return rows, arrays


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    out = {
        "mae": float(np.mean(abs_err)),
        "rmse": float(math.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "median_abs_error": float(np.median(abs_err)),
        "p90_abs_error": float(np.percentile(abs_err, 90)),
        "p95_abs_error": float(np.percentile(abs_err, 95)),
        "max_abs_error": float(np.max(abs_err)),
        "over_fraction": float(np.mean(err > 0)),
        "under_fraction": float(np.mean(err < 0)),
    }
    if np.std(y_true) > 0 and np.std(y_pred) > 0:
        out["corr"] = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        out["corr"] = 0.0
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    out["r2"] = float(1.0 - np.sum(err**2) / denom) if denom > 0 else 0.0
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(out_dir: Path, *, metrics: dict[str, Any], config: dict[str, Any], checkpoint: Path, metadata_jsonl: Path) -> None:
    target_names = list(config["target"]["names"])
    lines = [
        "# PEC Predictor JSONL Prediction",
        "",
        f"- Metadata JSONL: `{metadata_jsonl}`",
        f"- Checkpoint: `{checkpoint}`",
        f"- Main target: `{config['target']['main_name']}`",
        f"- Records: `{metrics['records']}`",
        "",
    ]
    if "targets" in metrics:
        lines += [
            "| target | high MAE | high RMSE | bias | corr | R2 | p90 abs | p95 abs |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in target_names:
            item = metrics["targets"][name]["high"]
            lines.append(
                f"| {name} | {item['mae']:.6g} | {item['rmse']:.6g} | {item['bias']:.6g} | "
                f"{item['corr']:.6g} | {item['r2']:.6g} | {item['p90_abs_error']:.6g} | {item['p95_abs_error']:.6g} |"
            )
        lines.append("")
    lines += [
        "## Files",
        "",
        "- `predictions.csv`: per-case predicted high bounds.",
        "- `metrics.json`: nested metrics if target MHA is present.",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    records = read_jsonl(args.metadata_jsonl)
    if args.limit is not None:
        records = records[: args.limit]

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    norm, normalization_source = resolve_normalization(
        config=config,
        checkpoint_path=checkpoint,
        checkpoint=ckpt,
        explicit_path=args.normalization,
    )
    dataset = PECJsonlDataset(
        records,
        config=config,
        value_mean=norm["value_mean"],
        value_std=norm["value_std"],
        use_targets=not args.source_only,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )

    device = resolve_device(config, args.device)
    model = build_model(config).to(device)
    model.load_state_dict(ckpt["model"])

    target_names = list(config["target"]["names"])
    rows, arrays = predict(model, loader, target_names, device)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "predictions.csv", rows)

    metrics: dict[str, Any] = {
        "config": str(args.config.resolve()),
        "checkpoint": str(checkpoint),
        "metadata_jsonl": str(args.metadata_jsonl.resolve()),
        "records": len(rows),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "normalization": normalization_source,
        "source_only": bool(args.source_only),
    }
    if "gt_high" in arrays:
        metrics["targets"] = {}
        for idx, name in enumerate(target_names):
            metrics["targets"][name] = {
                "high": metric_summary(arrays["gt_high"][:, idx], arrays["pred_high"][:, idx]),
                "log": metric_summary(arrays["gt_log"][:, idx], arrays["pred_log"][:, idx]),
            }
    write_json(args.out_dir / "metrics.json", metrics)
    write_report(args.out_dir, metrics=metrics, config=config, checkpoint=checkpoint, metadata_jsonl=args.metadata_jsonl)
    print(f"[done] wrote {args.out_dir / 'predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

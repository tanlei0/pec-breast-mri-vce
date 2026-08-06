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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pec_predictor.dataset import PECCacheDataset, collate_pec_batch  # noqa: E402
from pec_predictor.io import finite_values, load_config, read_jsonl, read_mha, resolve_normalization, write_json  # noqa: E402
from pec_predictor.model import build_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PEC predictor checkpoint.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--normalization",
        type=Path,
        default=None,
        help="Optional normalization.json. Defaults to a checkpoint sibling, checkpoint metadata, then config cache.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--gamma", type=float, default=2.2)
    parser.add_argument("--decode-upper-bound", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def resolve_device(config: dict[str, Any], override: str | None) -> torch.device:
    wanted = override or str(config["training"].get("device", "cuda"))
    if wanted == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable; using CPU")
        wanted = "cpu"
    return torch.device(wanted)


def make_loader(cache_path: Path, normalization: dict[str, np.ndarray], batch_size: int) -> DataLoader:
    dataset = PECCacheDataset(
        cache_path,
        value_mean=normalization["value_mean"],
        value_std=normalization["value_std"],
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_pec_batch,
    )


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"case_id": batch["case_id"]}
    for key, value in batch.items():
        if key == "case_id":
            continue
        out[key] = value.to(device, non_blocking=True)
    return out


@torch.no_grad()
def predict_split(
    model: nn.Module,
    loader: DataLoader,
    *,
    target_names: list[str],
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    model.eval()
    case_ids: list[str] = []
    pred_logs: list[np.ndarray] = []
    gt_logs: list[np.ndarray] = []
    gt_highs: list[np.ndarray] = []
    gt_ranges: list[np.ndarray] = []
    pre_mins: list[np.ndarray] = []
    for batch in loader:
        case_ids.extend(batch["case_id"])
        batch = batch_to_device(batch, device)
        pred = model(batch["stat_type_ids"], batch["levels"], batch["values"])
        pred_logs.append(pred.detach().cpu().numpy())
        gt_logs.append(batch["labels_log"].detach().cpu().numpy())
        gt_highs.append(batch["target_highs"].detach().cpu().numpy())
        gt_ranges.append(batch["target_ranges"].detach().cpu().numpy())
        pre_mins.append(batch["pre_min"].detach().cpu().numpy())

    pred_log = np.concatenate(pred_logs, axis=0)
    gt_log = np.concatenate(gt_logs, axis=0)
    gt_high = np.concatenate(gt_highs, axis=0)
    gt_range = np.concatenate(gt_ranges, axis=0)
    pre_min = np.concatenate(pre_mins, axis=0)
    pred_range = np.exp(pred_log)
    pred_high = pre_min[:, None] + pred_range

    rows: list[dict[str, Any]] = []
    for i, case_id in enumerate(case_ids):
        row: dict[str, Any] = {"case_id": case_id, "pre_min": float(pre_min[i])}
        for j, name in enumerate(target_names):
            row[f"{name}_gt_log_range"] = float(gt_log[i, j])
            row[f"{name}_pred_log_range"] = float(pred_log[i, j])
            row[f"{name}_gt_high"] = float(gt_high[i, j])
            row[f"{name}_pred_high"] = float(pred_high[i, j])
            row[f"{name}_high_error"] = float(pred_high[i, j] - gt_high[i, j])
            row[f"{name}_range_error"] = float(pred_range[i, j] - gt_range[i, j])
        rows.append(row)

    arrays = {
        "pred_log": pred_log,
        "gt_log": gt_log,
        "pred_high": pred_high,
        "gt_high": gt_high,
        "pred_range": pred_range,
        "gt_range": gt_range,
        "pre_min": pre_min,
    }
    return rows, arrays


def metric_summary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    rel_abs = abs_err / np.maximum(np.abs(y_true), 1.0e-6)
    out = {
        "mae": float(np.mean(abs_err)),
        "rmse": float(math.sqrt(np.mean(err**2))),
        "bias": float(np.mean(err)),
        "median_abs_error": float(np.median(abs_err)),
        "p90_abs_error": float(np.percentile(abs_err, 90)),
        "p95_abs_error": float(np.percentile(abs_err, 95)),
        "max_abs_error": float(np.max(abs_err)),
        "relative_mae": float(np.mean(rel_abs)),
        "relative_median_abs_error": float(np.median(rel_abs)),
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


def compute_metrics(arrays: dict[str, np.ndarray], target_names: list[str]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    pred_log = arrays["pred_log"]
    gt_log = arrays["gt_log"]
    pred_high = arrays["pred_high"]
    gt_high = arrays["gt_high"]
    pred_range = arrays["pred_range"]
    gt_range = arrays["gt_range"]

    for idx, name in enumerate(target_names):
        metrics[f"{name}_log"] = metric_summary(gt_log[:, idx], pred_log[:, idx])
        metrics[f"{name}_high"] = metric_summary(gt_high[:, idx], pred_high[:, idx])
        metrics[f"{name}_range"] = metric_summary(gt_range[:, idx], pred_range[:, idx])

    violations = pred_log[:, :-1] > pred_log[:, 1:]
    metrics["monotonic"] = {
        "case_violation_fraction": float(np.mean(np.any(violations, axis=1))),
        "pair_violation_fraction": float(np.mean(violations)),
        "max_violation_log": float(np.max(np.maximum(pred_log[:, :-1] - pred_log[:, 1:], 0.0))),
    }
    return metrics


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def encode_decode_with_predicted_high(
    target: np.ndarray,
    *,
    low: float,
    oracle_high: float,
    predicted_high: float,
    gamma: float,
) -> tuple[np.ndarray, dict[str, float]]:
    oracle_high = max(float(oracle_high), float(low) + 1.0e-6)
    predicted_high = max(float(predicted_high), float(low) + 1.0e-6)
    values = finite_values(target)
    linear = np.clip((target.astype(np.float32) - low) / (oracle_high - low), 0.0, 1.0)
    encoded = np.power(linear, 1.0 / gamma) if gamma > 0 else linear
    uint8 = np.clip(np.rint(encoded * 255.0), 0, 255).astype(np.uint8)
    decoded_x = np.clip(uint8.astype(np.float32) / 255.0, 0.0, 1.0)
    if gamma > 0:
        decoded_x = np.power(decoded_x, gamma)
    recon = decoded_x * (predicted_high - low) + low
    return recon.astype(np.float32), {
        "clip_low_frac": float(np.mean(values < low)),
        "clip_high_frac": float(np.mean(values > oracle_high)),
    }


def compute_image_metrics(
    config: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    split: str,
    target_name: str,
    gamma: float,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    if split != "val":
        return [], {}
    records = read_jsonl(config["data"]["val_jsonl"])
    by_case = {str(row["case_id"]): row for row in rows}
    image_rows: list[dict[str, Any]] = []
    for record in records:
        case_id = str(record[config["data"].get("case_id_column", "case_id")])
        pred_row = by_case.get(case_id)
        if pred_row is None:
            continue
        pre, _ = read_mha(record[config["data"]["input_mha_column"]])
        target, _ = read_mha(record[config["data"]["target_mha_column"]])
        low = float(np.min(finite_values(pre)))
        oracle_high = float(pred_row[f"{target_name}_gt_high"])
        predicted_high = float(pred_row[f"{target_name}_pred_high"])
        recon, info = encode_decode_with_predicted_high(
            target,
            low=low,
            oracle_high=oracle_high,
            predicted_high=predicted_high,
            gamma=gamma,
        )
        err = recon.astype(np.float64) - target.astype(np.float64)
        row: dict[str, Any] = {
            "case_id": case_id,
            "target": target_name,
            "mse": float(np.mean(err**2)),
            "mae": float(np.mean(np.abs(err))),
            "max_abs": float(np.max(np.abs(err))),
            "psnr": float(20.0 * np.log10(max(float(np.max(target) - np.min(target)), 1.0e-6) / max(math.sqrt(float(np.mean(err**2))), 1.0e-12))),
            **info,
        }
        mask_path = record.get("mask_mha")
        if mask_path:
            mask, _ = read_mha(mask_path)
            mask_bool = mask > 0
            if np.any(mask_bool):
                roi_err = err[mask_bool]
                row["roi_mse"] = float(np.mean(roi_err**2))
                row["roi_mae"] = float(np.mean(np.abs(roi_err)))
                row["roi_max_abs"] = float(np.max(np.abs(roi_err)))
        image_rows.append(row)

    summary: dict[str, float] = {}
    if image_rows:
        numeric_keys = [key for key, value in image_rows[0].items() if isinstance(value, (float, int))]
        for key in numeric_keys:
            values = np.asarray([float(row[key]) for row in image_rows if key in row], dtype=np.float64)
            if values.size:
                summary[f"{key}_mean"] = float(np.mean(values))
                summary[f"{key}_median"] = float(np.median(values))
                summary[f"{key}_p90"] = float(np.percentile(values, 90))
    return image_rows, summary


def markdown_metrics(split_metrics: dict[str, Any], target_names: list[str]) -> str:
    lines = [
        "| target | high MAE | high RMSE | high bias | high corr | high R2 | log MAE | range MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in target_names:
        high = split_metrics[f"{name}_high"]
        log = split_metrics[f"{name}_log"]
        rng = split_metrics[f"{name}_range"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    f"{high['mae']:.6g}",
                    f"{high['rmse']:.6g}",
                    f"{high['bias']:.6g}",
                    f"{high['corr']:.6g}",
                    f"{high['r2']:.6g}",
                    f"{log['mae']:.6g}",
                    f"{rng['mae']:.6g}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    *,
    config: dict[str, Any],
    checkpoint: Path,
    all_metrics: dict[str, Any],
    image_summary: dict[str, float],
) -> None:
    target_names = list(config["target"]["names"])
    main = str(config["target"]["main_name"])
    lines = [
        "# PEC Predictor Evaluation",
        "",
        f"- Config: `{config['experiment']['name']}`",
        f"- Checkpoint: `{checkpoint}`",
        f"- Main target: `{main}`",
        "",
    ]
    for split, metrics in all_metrics.items():
        lines += [
            f"## {split.title()} Metrics",
            "",
            markdown_metrics(metrics, target_names),
            "",
            "Monotonicity:",
            "",
            f"- case violation fraction: `{metrics['monotonic']['case_violation_fraction']:.6g}`",
            f"- pair violation fraction: `{metrics['monotonic']['pair_violation_fraction']:.6g}`",
            "",
        ]
    if image_summary:
        lines += [
            "## Val Predicted-high Decode Upper Bound",
            "",
            "This assumes the normalized generated image is oracle-perfect and measures only high-bound prediction damage.",
            "",
            "| metric | value |",
            "| --- | ---: |",
        ]
        for key in sorted(image_summary):
            lines.append(f"| {key} | {image_summary[key]:.6g} |")
        lines.append("")
    lines += [
        "## Files",
        "",
        "- `metrics.json`: full nested metrics.",
        "- `predictions_train.csv` / `predictions_val.csv`: per-case predicted highs.",
        "- `decode_upper_bound_val.csv`: per-case image-space effect of predicted q99p99 high.",
        "- `plots/`: quick scatter and error plots if matplotlib is available.",
        "",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_plots(out_dir: Path, predictions_by_split: dict[str, list[dict[str, Any]]], target_name: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable, skipping plots: {exc}")
        return
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in predictions_by_split.items():
        if not rows:
            continue
        gt = np.asarray([float(row[f"{target_name}_gt_high"]) for row in rows])
        pred = np.asarray([float(row[f"{target_name}_pred_high"]) for row in rows])
        err = pred - gt
        lo = float(min(np.min(gt), np.min(pred)))
        hi = float(max(np.max(gt), np.max(pred)))
        plt.figure(figsize=(5, 5))
        plt.scatter(gt, pred, s=18, alpha=0.75)
        plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
        plt.xlabel(f"GT {target_name} high")
        plt.ylabel(f"Pred {target_name} high")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{split}_{target_name}_scatter.png", dpi=180)
        plt.close()

        plt.figure(figsize=(7, 4))
        plt.hist(err, bins=30, color="#3b82f6", alpha=0.85)
        plt.axvline(0, color="black", linewidth=1)
        plt.xlabel(f"Pred - GT {target_name} high")
        plt.ylabel("count")
        plt.tight_layout()
        plt.savefig(plots_dir / f"{split}_{target_name}_error_hist.png", dpi=180)
        plt.close()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    out_dir = args.out_dir or (Path(config["experiment"]["output_dir"]) / "eval_best")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint or (Path(config["experiment"]["output_dir"]) / "checkpoint_best.pt")
    checkpoint = checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    device = resolve_device(config, args.device)
    cache_dir = Path(config["data"]["cache_dir"])
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    normalization, normalization_source = resolve_normalization(
        config=config,
        checkpoint_path=checkpoint,
        checkpoint=ckpt,
        explicit_path=args.normalization,
    )
    target_names = list(config["target"]["names"])
    main_target = str(config["target"]["main_name"])

    model = build_model(config).to(device)
    # This checkpoint is produced locally by scripts/train.py and contains the
    # config plus NumPy normalization arrays in addition to the state dict.
    # PyTorch >=2.6 defaults to weights_only=True, which rejects those trusted
    # metadata objects unless the legacy/full loader is requested explicitly.
    model.load_state_dict(ckpt["model"])

    all_metrics: dict[str, Any] = {}
    predictions_by_split: dict[str, list[dict[str, Any]]] = {}
    arrays_by_split: dict[str, dict[str, np.ndarray]] = {}
    for split in args.splits:
        loader = make_loader(cache_dir / f"{split}.npz", normalization, args.batch_size)
        rows, arrays = predict_split(model, loader, target_names=target_names, device=device)
        predictions_by_split[split] = rows
        arrays_by_split[split] = arrays
        write_csv(out_dir / f"predictions_{split}.csv", rows)
        all_metrics[split] = compute_metrics(arrays, target_names)

    image_summary: dict[str, float] = {}
    if args.decode_upper_bound and "val" in predictions_by_split:
        image_rows, image_summary = compute_image_metrics(
            config,
            predictions_by_split["val"],
            split="val",
            target_name=main_target,
            gamma=args.gamma,
        )
        write_csv(out_dir / "decode_upper_bound_val.csv", image_rows)

    write_json(
        out_dir / "metrics.json",
        {
            "checkpoint": str(checkpoint),
            "config": str(args.config.resolve()),
            "epoch": int(ckpt.get("epoch", -1)),
            "normalization": normalization_source,
            "splits": all_metrics,
            "decode_upper_bound_val": image_summary,
        },
    )
    write_report(out_dir, config=config, checkpoint=checkpoint, all_metrics=all_metrics, image_summary=image_summary)
    write_plots(out_dir, predictions_by_split, main_target)
    print(f"[done] wrote {out_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

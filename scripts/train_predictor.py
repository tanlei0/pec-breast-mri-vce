#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pec_predictor.dataset import PECCacheDataset, collate_pec_batch  # noqa: E402
from pec_predictor.io import ensure_dir, load_config, write_json  # noqa: E402
from pec_predictor.model import build_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PEC V1 intensity-token Transformer.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Build dataloaders/model and run one forward/loss only.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(config: dict[str, Any]) -> torch.device:
    wanted = str(config["training"].get("device", "cuda"))
    if wanted == "cuda" and not torch.cuda.is_available():
        print("[warn] config requests cuda but CUDA is unavailable; falling back to cpu")
        wanted = "cpu"
    return torch.device(wanted)


def load_normalization(cache_dir: Path) -> dict[str, np.ndarray]:
    path = cache_dir / "normalization.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "value_mean": np.asarray(data["value_mean"], dtype=np.float32),
        "value_std": np.asarray(data["value_std"], dtype=np.float32),
    }


def make_loader(
    cache_path: Path,
    *,
    config: dict[str, Any],
    normalization: dict[str, float],
    train: bool,
) -> DataLoader:
    dataset = PECCacheDataset(
        cache_path,
        value_mean=normalization["value_mean"],
        value_std=normalization["value_std"],
    )
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=train,
        num_workers=int(config["training"].get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_pec_batch,
    )


def make_adamw_parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    zero_decay_keywords = (
        "value_tokenizer",
        "stat_type_embedding",
        "level_embedding",
        "cls_token",
        "norm",
        "normalization",
    )
    zero_decay_params: list[nn.Parameter] = []
    decay_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        use_zero_decay = (
            param.ndim == 1
            or name.endswith(".bias")
            or any(keyword in name for keyword in zero_decay_keywords)
        )
        if use_zero_decay:
            zero_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": zero_decay_params, "weight_decay": 0.0},
    ]


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {"case_id": batch["case_id"]}
    for key, value in batch.items():
        if key == "case_id":
            continue
        out[key] = value.to(device, non_blocking=True)
    return out


def tau_key(tau: float) -> str:
    return str(float(tau)).replace(".", "p").replace("-", "m")


def pinball_loss(pred: torch.Tensor, target: torch.Tensor, tau: float) -> torch.Tensor:
    err = target - pred
    return torch.maximum(float(tau) * err, (float(tau) - 1.0) * err)


def loss_fn(pred: torch.Tensor, labels: torch.Tensor, config: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
    loss_cfg = config["loss"]
    target_names = list(config["target"]["names"])
    main_idx = target_names.index(config["target"]["main_name"])
    criterion = nn.SmoothL1Loss(beta=float(loss_cfg.get("beta", 0.1)), reduction="none")
    aux_indices = [idx for idx in range(len(target_names)) if idx != main_idx]

    loss_type = str(loss_cfg.get("type", "smooth_l1"))
    if loss_type == "smooth_l1":
        per_target = criterion(pred, labels).mean(dim=0)
        main = per_target[main_idx] * float(loss_cfg["main_weight"])
        aux = per_target[aux_indices].mean() * float(loss_cfg["aux_weight"]) if aux_indices else pred.new_tensor(0.0)
        main_raw = per_target[main_idx]
        under = pred.new_tensor(0.0)
    elif loss_type == "smooth_l1_under":
        per_target = criterion(pred, labels).mean(dim=0)
        main_raw = per_target[main_idx]
        under_raw = torch.relu(labels[:, main_idx] - pred[:, main_idx]).mean()
        under = under_raw * float(loss_cfg.get("under_weight", 0.0))
        main = main_raw * float(loss_cfg["main_weight"]) + under
        aux = per_target[aux_indices].mean() * float(loss_cfg["aux_weight"]) if aux_indices else pred.new_tensor(0.0)
    elif loss_type == "hybrid_pinball_main":
        tau = float(loss_cfg.get("main_tau", 0.6))
        main_raw = pinball_loss(pred[:, main_idx], labels[:, main_idx], tau).mean()
        main = main_raw * float(loss_cfg["main_weight"])
        aux = (
            criterion(pred[:, aux_indices], labels[:, aux_indices]).mean()
            * float(loss_cfg["aux_weight"])
            if aux_indices
            else pred.new_tensor(0.0)
        )
        under = pred.new_tensor(0.0)
    else:
        raise ValueError(f"unsupported loss.type: {loss_type}")

    monotonic = torch.relu(pred[:, :-1] - pred[:, 1:]).mean() * float(loss_cfg.get("monotonic_weight", 0.0))
    total = main + aux + monotonic
    metrics = {
        "loss": float(total.detach().cpu()),
        "main_loss": float(main.detach().cpu()),
        "main_raw_loss": float(main_raw.detach().cpu()),
        "aux_loss": float(aux.detach().cpu()),
        "under_loss": float(under.detach().cpu()),
        "monotonic_loss": float(monotonic.detach().cpu()),
    }
    return total, metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, config: dict[str, Any], device: torch.device) -> dict[str, float]:
    model.eval()
    target_names = list(config["target"]["names"])
    pred_logs: list[np.ndarray] = []
    gt_logs: list[np.ndarray] = []
    gt_highs: list[np.ndarray] = []
    pre_mins: list[np.ndarray] = []
    losses: list[float] = []
    for batch in loader:
        batch = batch_to_device(batch, device)
        pred = model(batch["stat_type_ids"], batch["levels"], batch["values"])
        loss, _ = loss_fn(pred, batch["labels_log"], config)
        losses.append(float(loss.detach().cpu()))
        pred_logs.append(pred.detach().cpu().numpy())
        gt_logs.append(batch["labels_log"].detach().cpu().numpy())
        gt_highs.append(batch["target_highs"].detach().cpu().numpy())
        pre_mins.append(batch["pre_min"].detach().cpu().numpy())
    pred_log = np.concatenate(pred_logs, axis=0)
    gt_log = np.concatenate(gt_logs, axis=0)
    gt_high = np.concatenate(gt_highs, axis=0)
    pre_min = np.concatenate(pre_mins, axis=0)[:, None]
    pred_high = pre_min + np.exp(pred_log)

    metrics: dict[str, float] = {"loss": float(np.mean(losses))}
    for idx, name in enumerate(target_names):
        log_err = pred_log[:, idx] - gt_log[:, idx]
        high_err = pred_high[:, idx] - gt_high[:, idx]
        metrics[f"{name}_log_mae"] = float(np.mean(np.abs(log_err)))
        metrics[f"{name}_log_rmse"] = float(math.sqrt(np.mean(log_err**2)))
        metrics[f"{name}_high_mae"] = float(np.mean(np.abs(high_err)))
        metrics[f"{name}_high_rmse"] = float(math.sqrt(np.mean(high_err**2)))
        metrics[f"{name}_high_bias"] = float(np.mean(high_err))
        metrics[f"{name}_high_under_fraction"] = float(np.mean(high_err < 0))
        metrics[f"{name}_high_over_fraction"] = float(np.mean(high_err > 0))
        if np.std(pred_high[:, idx]) > 0 and np.std(gt_high[:, idx]) > 0:
            metrics[f"{name}_high_corr"] = float(np.corrcoef(pred_high[:, idx], gt_high[:, idx])[0, 1])
        else:
            metrics[f"{name}_high_corr"] = 0.0
        if str(config["loss"].get("type", "")) == "hybrid_pinball_main":
            tau = float(config["loss"].get("main_tau", 0.6))
            err = gt_log[:, idx] - pred_log[:, idx]
            pinball = np.maximum(tau * err, (tau - 1.0) * err)
            metrics[f"{name}_log_pinball_tau{tau_key(tau)}"] = float(np.mean(pinball))
    return metrics


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.train()
    grad_clip = float(config["training"].get("grad_clip_norm", 0.0))
    losses: list[float] = []
    for batch in tqdm(loader, desc="train", leave=False):
        batch = batch_to_device(batch, device)
        pred = model(batch["stat_type_ids"], batch["levels"], batch["values"])
        loss, _ = loss_fn(pred, batch["labels_log"], config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return {"loss": float(np.mean(losses))}


def write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in history:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)


def write_history_plot(path: Path, history: list[dict[str, Any]], main_name: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    keys = [
        ("train_loss", "train loss"),
        ("val_loss", "val loss"),
        (f"train_eval_{main_name}_high_mae", f"train {main_name} high MAE"),
        (f"val_{main_name}_high_mae", f"val {main_name} high MAE"),
        (f"val_{main_name}_high_corr", f"val {main_name} high corr"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in keys[:4]:
        values = [row.get(key) for row in history]
        if all(value is not None for value in values):
            axes[0].plot(epochs, values, label=label)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss / MAE")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.25)

    key, label = keys[4]
    values = [row.get(key) for row in history]
    if all(value is not None for value in values):
        axes[1].plot(epochs, values, label=label, color="#10b981")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("corr")
    axes[1].set_ylim(-1.0, 1.0)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config["experiment"]["seed"]))
    out_dir = Path(config["experiment"]["output_dir"])
    if args.overwrite and out_dir.exists() and not args.dry_run:
        shutil.rmtree(out_dir)
    ensure_dir(out_dir)
    cache_dir = Path(config["data"]["cache_dir"])
    normalization = load_normalization(cache_dir)

    train_loader = make_loader(cache_dir / "train.npz", config=config, normalization=normalization, train=True)
    val_loader = make_loader(cache_dir / "val.npz", config=config, normalization=normalization, train=False)
    device = resolve_device(config)
    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    first_batch = batch_to_device(next(iter(train_loader)), device)
    pred = model(first_batch["stat_type_ids"], first_batch["levels"], first_batch["values"])
    loss, dry_metrics = loss_fn(pred, first_batch["labels_log"], config)
    summary = {
        "config": str(args.config.resolve()),
        "device": str(device),
        "torch_version": torch.__version__,
        "model_backend": config["model"].get("official_backend", "torch.nn.TransformerEncoder"),
        "n_params": int(n_params),
        "trainable_params": int(trainable_params),
        "train_batches": len(train_loader),
        "val_batches": len(val_loader),
        "batch_size": int(config["training"]["batch_size"]),
        "tokens_per_case": int(first_batch["values"].shape[1]),
        "outputs": list(config["target"]["names"]),
        "dry_run_loss": dry_metrics,
        "prediction_shape": list(pred.shape),
    }
    write_json(out_dir / "dry_run_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.dry_run:
        print(f"[done] dry run only; wrote {out_dir / 'dry_run_summary.json'}")
        return 0

    weight_decay = float(config["training"]["weight_decay"])
    params = (
        make_adamw_parameter_groups(model, weight_decay)
        if bool(config["training"].get("zero_weight_decay_for_tokenizer_norm_bias", True))
        else model.parameters()
    )
    optimizer = torch.optim.AdamW(
        params,
        lr=float(config["training"]["learning_rate"]),
        weight_decay=weight_decay if not isinstance(params, list) else 0.0,
    )
    epochs = int(config["training"]["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    metric_name = str(config["training"]["checkpoint_metric"])
    best_metric = float("inf")
    best_epoch = 0
    loss_type = str(config["loss"].get("type", "smooth_l1"))
    main_name = str(config["target"]["main_name"])
    secondary_metric_name = config["training"].get("secondary_checkpoint_metric")
    if secondary_metric_name is None and loss_type == "hybrid_pinball_main":
        tau = float(config["loss"].get("main_tau", 0.6))
        secondary_metric_name = f"val_{main_name}_log_pinball_tau{tau_key(tau)}"
    secondary_metric_name = str(secondary_metric_name) if secondary_metric_name else ""
    secondary_checkpoint_name = str(config["training"].get("secondary_checkpoint_name", "checkpoint_best_pinball.pt"))
    best_secondary_metric = float("inf")
    best_secondary_epoch = 0
    patience = int(config["training"].get("early_stop_patience", 0))
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, config, device)
        train_eval_metrics = (
            evaluate(model, train_loader, config, device)
            if bool(config["training"].get("eval_train_every_epoch", True))
            else {}
        )
        val_metrics = evaluate(model, val_loader, config, device)
        scheduler.step()
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            **{f"train_eval_{key}": value for key, value in train_eval_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        write_json(out_dir / "history.json", {"history": history})
        if bool(config["training"].get("write_history_csv", True)):
            write_history_csv(out_dir / "history.csv", history)
        if bool(config["training"].get("plot_history_every_epoch", True)):
            write_history_plot(out_dir / "plots" / "training_curves.png", history, config["target"]["main_name"])
        current = float(row.get(metric_name, row.get(f"val_{config['target']['main_name']}_high_mae", float("inf"))))
        print(json.dumps(row, ensure_ascii=False))
        if current < best_metric:
            best_metric = current
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "config": config, "normalization": normalization, "epoch": epoch}, out_dir / "checkpoint_best.pt")
        if secondary_metric_name:
            secondary_current = float(row.get(secondary_metric_name, float("inf")))
            if secondary_current < best_secondary_metric:
                best_secondary_metric = secondary_current
                best_secondary_epoch = epoch
                torch.save(
                    {"model": model.state_dict(), "config": config, "normalization": normalization, "epoch": epoch},
                    out_dir / secondary_checkpoint_name,
                )
        if patience > 0 and epoch - best_epoch >= patience:
            print(f"[early-stop] no improvement for {patience} epochs")
            break

    torch.save({"model": model.state_dict(), "config": config, "normalization": normalization, "epoch": epoch}, out_dir / "checkpoint_last.pt")
    print(f"[done] best {metric_name}: {best_metric:.6g} at epoch {best_epoch}")
    if secondary_metric_name:
        print(
            f"[done] best {secondary_metric_name}: {best_secondary_metric:.6g} "
            f"at epoch {best_secondary_epoch} -> {secondary_checkpoint_name}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

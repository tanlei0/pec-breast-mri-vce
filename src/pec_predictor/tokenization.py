from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .io import finite_values


STAT_TYPE_TO_ID = {
    "quantile": 0,
    "tail_mean": 1,
    "topk_mean": 2,
    "fraction_above": 3,
    "mean": 4,
    "std": 5,
    "iqr": 6,
    "tail_spread_99_90": 7,
    "tail_spread_99p9_99": 8,
    "positive_fraction": 9,
    "height": 10,
    "width": 11,
    "log_area": 12,
}


@dataclass(frozen=True)
class TokenSpec:
    stat_type: str
    level: float
    description: str


def percentile_name(percentile: float) -> str:
    if float(percentile).is_integer():
        return f"q{int(percentile)}"
    return "q" + str(percentile).replace(".", "p")


def high_target_percentile(name: str) -> float | None:
    if name == "max":
        return None
    if name.startswith("q"):
        return float(name[1:].replace("p", "."))
    raise ValueError(f"unsupported high target name: {name}")


def tail_level_encoding(percentile: float) -> float:
    p = float(percentile) / 100.0
    eps = 1.0e-6
    if p >= 0.5:
        return float(-np.log10(max(1.0 - p, eps)))
    return float(-(-np.log10(max(p, eps))))


def threshold_level_encoding(threshold: float) -> float:
    return float(np.sign(threshold) * np.log1p(abs(float(threshold))))


def topk_level_encoding(k: int) -> float:
    return float(np.log2(max(int(k), 1)))


def build_token_specs(config: dict[str, Any]) -> list[TokenSpec]:
    tokenizer = config["tokenizer"]
    specs: list[TokenSpec] = []
    for p in tokenizer["quantile_levels"]:
        p = float(p)
        specs.append(TokenSpec("quantile", tail_level_encoding(p), percentile_name(p)))
    for p in tokenizer["tail_mean_levels"]:
        p = float(p)
        specs.append(TokenSpec("tail_mean", tail_level_encoding(p), f"tail_mean_ge_{percentile_name(p)}"))
    for k in tokenizer["topk_mean"]:
        k = int(k)
        specs.append(TokenSpec("topk_mean", topk_level_encoding(k), f"top{k}_mean"))
    for threshold in tokenizer["fraction_above_thresholds"]:
        threshold = float(threshold)
        specs.append(TokenSpec("fraction_above", threshold_level_encoding(threshold), f"frac_gt_{threshold:g}"))
    for name in tokenizer["summary_stats"]:
        if name not in STAT_TYPE_TO_ID:
            raise ValueError(f"unknown summary stat token: {name}")
        specs.append(TokenSpec(name, 0.0, name))
    for name in tokenizer["shape_tokens"]:
        if name not in STAT_TYPE_TO_ID:
            raise ValueError(f"unknown shape token: {name}")
        specs.append(TokenSpec(name, 0.0, name))
    return specs


def tokenize_pre_image(pre: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[TokenSpec]]:
    values = finite_values(pre)
    h, w = pre.shape[-2], pre.shape[-1]
    tokenizer = config["tokenizer"]
    specs = build_token_specs(config)
    out_values: list[float] = []

    for p in tokenizer["quantile_levels"]:
        out_values.append(float(np.percentile(values, float(p))))

    for p in tokenizer["tail_mean_levels"]:
        threshold = float(np.percentile(values, float(p)))
        tail = values[values >= threshold]
        out_values.append(float(np.mean(tail)) if tail.size else float(threshold))

    sorted_values = np.sort(values)
    for k in tokenizer["topk_mean"]:
        kk = min(int(k), sorted_values.size)
        out_values.append(float(np.mean(sorted_values[-kk:])))

    for threshold in tokenizer["fraction_above_thresholds"]:
        out_values.append(float(np.mean(values > float(threshold))))

    q25, q75 = np.percentile(values, [25, 75])
    q90, q99, q999 = np.percentile(values, [90, 99, 99.9])
    summary_values = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "iqr": float(q75 - q25),
        "tail_spread_99_90": float(q99 - q90),
        "tail_spread_99p9_99": float(q999 - q99),
        "positive_fraction": float(np.mean(values > 0)),
    }
    for name in tokenizer["summary_stats"]:
        out_values.append(summary_values[name])

    shape_values = {
        "height": float(h),
        "width": float(w),
        "log_area": float(np.log1p(float(h * w))),
    }
    for name in tokenizer["shape_tokens"]:
        out_values.append(shape_values[name])

    if len(out_values) != len(specs):
        raise RuntimeError(f"token value/spec count mismatch: {len(out_values)} != {len(specs)}")

    stat_type_ids = np.asarray([STAT_TYPE_TO_ID[spec.stat_type] for spec in specs], dtype=np.int64)
    levels = np.asarray([spec.level for spec in specs], dtype=np.float32)
    token_values = np.asarray(out_values, dtype=np.float32)
    return stat_type_ids, levels, token_values, specs


def compute_targets(pre: np.ndarray, target: np.ndarray, config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    pre_values = finite_values(pre)
    target_values = finite_values(target)
    pre_min = float(np.min(pre_values))
    eps = float(config["target"].get("eps", 1.0e-6))
    highs: list[float] = []
    ranges: list[float] = []
    logs: list[float] = []
    for name in config["target"]["names"]:
        percentile = high_target_percentile(name)
        high = float(np.max(target_values)) if percentile is None else float(np.percentile(target_values, percentile))
        dynamic_range = max(high - pre_min, eps)
        highs.append(high)
        ranges.append(dynamic_range)
        logs.append(float(np.log(dynamic_range)))
    return (
        np.asarray(logs, dtype=np.float32),
        np.asarray(highs, dtype=np.float32),
        np.asarray(ranges, dtype=np.float32),
        pre_min,
    )

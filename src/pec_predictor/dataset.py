from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class PECCacheDataset(Dataset):
    def __init__(
        self,
        cache_path: str | Path,
        *,
        value_mean: float | np.ndarray,
        value_std: float | np.ndarray,
    ) -> None:
        data = np.load(cache_path, allow_pickle=False)
        self.case_ids = data["case_ids"]
        self.stat_type_ids = data["stat_type_ids"].astype(np.int64)
        self.levels = data["levels"].astype(np.float32)
        values = data["values"].astype(np.float32)
        mean = np.asarray(value_mean, dtype=np.float32)
        std = np.maximum(np.asarray(value_std, dtype=np.float32), 1.0e-6)
        self.values = ((values - mean.reshape(1, -1)) / std.reshape(1, -1)).astype(np.float32)
        self.labels_log = data["labels_log"].astype(np.float32)
        self.target_highs = data["target_highs"].astype(np.float32)
        self.target_ranges = data["target_ranges"].astype(np.float32)
        self.pre_min = data["pre_min"].astype(np.float32)

    def __len__(self) -> int:
        return int(self.values.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "case_id": str(self.case_ids[index]),
            "stat_type_ids": torch.from_numpy(self.stat_type_ids[index]),
            "levels": torch.from_numpy(self.levels[index]),
            "values": torch.from_numpy(self.values[index]),
            "labels_log": torch.from_numpy(self.labels_log[index]),
            "target_highs": torch.from_numpy(self.target_highs[index]),
            "target_ranges": torch.from_numpy(self.target_ranges[index]),
            "pre_min": torch.tensor(self.pre_min[index], dtype=torch.float32),
        }


def collate_pec_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "case_id": [item["case_id"] for item in batch],
        "stat_type_ids": torch.stack([item["stat_type_ids"] for item in batch], dim=0),
        "levels": torch.stack([item["levels"] for item in batch], dim=0),
        "values": torch.stack([item["values"] for item in batch], dim=0),
        "labels_log": torch.stack([item["labels_log"] for item in batch], dim=0),
        "target_highs": torch.stack([item["target_highs"] for item in batch], dim=0),
        "target_ranges": torch.stack([item["target_ranges"] for item in batch], dim=0),
        "pre_min": torch.stack([item["pre_min"] for item in batch], dim=0),
    }

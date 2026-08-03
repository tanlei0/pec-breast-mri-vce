from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


Image.MAX_IMAGE_PIXELS = None


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def resolve_records(
    jsonl_path: str | Path,
    *,
    limit: int | None = None,
    case_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    records = read_jsonl(jsonl_path)
    if case_ids:
        wanted = set(case_ids)
        records = [record for record in records if str(record.get("case_id")) in wanted]
        missing = sorted(wanted - {str(record.get("case_id")) for record in records})
        if missing:
            raise FileNotFoundError(f"case id(s) not found in {jsonl_path}: {missing}")
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"no records selected from {jsonl_path}")
    return records


def image_transform(size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


def mask_transform(size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.CenterCrop((size, size)),
            transforms.ToTensor(),
            transforms.Lambda(lambda tensor: (tensor > 0.5).float()),
        ]
    )


@dataclass(frozen=True)
class MamaRecordColumns:
    source: str = "source"
    target: str = "target"
    caption: str = "caption"
    mask: str = "mask"
    contra_mask: str = "contra_mask"


class MamaEasyControlJsonlDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str | Path,
        *,
        image_size: int = 512,
        columns: MamaRecordColumns = MamaRecordColumns(),
        limit: int | None = None,
        case_ids: list[str] | None = None,
        prompt_column: str | None = None,
        fallback_prompt: str | None = None,
        mask_column: str | None = "mask",
        contra_mask_column: str | None = None,
        caption_dropout_prob: float = 0.0,
    ) -> None:
        self.records = resolve_records(jsonl_path, limit=limit, case_ids=case_ids)
        self.columns = columns
        self.prompt_column = prompt_column or columns.caption
        self.fallback_prompt = fallback_prompt
        self.mask_column = mask_column
        self.contra_mask_column = contra_mask_column
        self.caption_dropout_prob = caption_dropout_prob
        self.transform = image_transform(image_size)
        self.mask_transform = mask_transform(image_size)

    def __len__(self) -> int:
        return len(self.records)

    def _load_rgb(self, path: str) -> torch.Tensor:
        image = Image.open(path).convert("RGB")
        return self.transform(image)

    def _load_mask(self, path: str) -> torch.Tensor:
        image = Image.open(path).convert("L")
        return self.mask_transform(image)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        prompt = record.get(self.prompt_column) or self.fallback_prompt
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{record.get('case_id', index)}: missing prompt in column {self.prompt_column!r}")
        if self.caption_dropout_prob > 0 and random.random() < self.caption_dropout_prob:
            prompt = " "
        prompt_text = prompt if prompt == " " else prompt.strip()
        item = {
            "source": self._load_rgb(str(record[self.columns.source])),
            "target": self._load_rgb(str(record[self.columns.target])),
            "prompt": prompt_text,
            "case_id": str(record.get("case_id", index)),
            "record": record,
        }
        if self.mask_column is not None:
            mask_path = record.get(self.mask_column)
            if mask_path:
                item["mask"] = self._load_mask(str(mask_path))
        if self.contra_mask_column is not None:
            contra_path = record.get(self.contra_mask_column)
            if contra_path:
                item["contra_mask"] = self._load_mask(str(contra_path))
        return item


def collate_mama_easycontrol(batch: list[dict[str, Any]]) -> dict[str, Any]:
    collated = {
        "source": torch.stack([item["source"] for item in batch]).contiguous(),
        "target": torch.stack([item["target"] for item in batch]).contiguous(),
        "prompt": [item["prompt"] for item in batch],
        "case_id": [item["case_id"] for item in batch],
        "record": [item["record"] for item in batch],
    }
    if all("mask" in item for item in batch):
        collated["mask"] = torch.stack([item["mask"] for item in batch]).contiguous()
    else:
        collated["mask"] = None
    if all("contra_mask" in item for item in batch):
        collated["contra_mask"] = torch.stack([item["contra_mask"] for item in batch]).contiguous()
    else:
        collated["contra_mask"] = None
    return collated

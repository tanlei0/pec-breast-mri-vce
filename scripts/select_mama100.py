#!/usr/bin/env python3
"""Select the paper's MAMA100 case IDs from an official preprocessing JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=Path("splits/mama100.json"))
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split = json.loads(args.split.read_text(encoding="utf-8"))
    order = {case_id: i for i, case_id in enumerate(split["case_ids"])}
    records = [
        json.loads(line)
        for line in args.source_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = [row for row in records if str(row.get("case_id")) in order]
    selected.sort(key=lambda row: order[str(row["case_id"])])
    found = {str(row["case_id"]) for row in selected}
    missing = [case_id for case_id in split["case_ids"] if case_id not in found]
    if missing:
        raise ValueError(f"{len(missing)} MAMA100 cases are absent; first missing: {missing[:5]}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
        encoding="utf-8",
    )
    print(f"Wrote {len(selected)} records to {args.output}")


if __name__ == "__main__":
    main()

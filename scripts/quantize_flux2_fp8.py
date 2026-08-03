#!/usr/bin/env python3
"""Create the FP8 weight-only transformer used by the challenge runtime.

This converts a user-obtained FLUX.2 base model. It does not merge or quantize
the PEC LoRA, and the converted base model remains subject to the FLUX license.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import Flux2Transformer2DModel, TorchAoConfig
from torchao.quantization import Float8WeightOnlyConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-base-9B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    transformer = Flux2Transformer2DModel.from_pretrained(
        args.model,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=TorchAoConfig(Float8WeightOnlyConfig()),
        device_map={"": args.device},
    )
    transformer.save_pretrained(args.output, safe_serialization=False)
    print(f"Saved FP8 weight-only transformer to {args.output}")


if __name__ == "__main__":
    main()

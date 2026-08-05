#!/usr/bin/env python3
"""Prepare a minimal, portable Hugging Face release from the challenge stage.

Only the final LoRA, fixed prompt embedding, PEC predictor, and intensity
encoding contract are selected. FLUX.2 base-model, VAE, and quantized files are
never copied.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import torch
import yaml
from safetensors import safe_open


BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-9B"
EXPECTED_SOURCES = {
    "lora/easycontrol_lora.safetensors": {
        "bytes": 218_131_560,
        "sha256": "fe054420d23ef6cadf6d2203bad86bdb960b1605b5dd2c0b601f318a56e7a150",
    },
    "prompt/prompt_da_peakpost_bf16.pt": {
        "bytes": 12_585_113,
        "sha256": "2889ae856ee33d2726f44e8f4f13b8e616a3acf45f7d7f7663a572f63b2fb293",
    },
    "pec/checkpoint_best.pt": {
        "bytes": 2_798_744,
        "sha256": "fd90d2bd273f30e64d1b23f34ca58228afeca22821cd30fbeb78c850634062d8",
    },
    "pec/config.yaml": {
        "bytes": 2_434,
        "sha256": "99f87219a8120a84957b9c36e16d0510d90e638fe6fbb79cad6526fb07ff67eb",
    },
    "pec/normalization.json": {
        "bytes": 2_482,
        "sha256": "c31dfc57b9cfeb8f733de7cf685e76d7c7fc82274221a3db317f78df60670136",
    },
    "encoding.json": {
        "bytes": 171,
        "sha256": "4148eb2d62e4f1a2d32ea2efe1b7bbf0269fbeeb67b0b71f0758d4b86f00d74a",
    },
}
UNCHANGED = {
    "lora/easycontrol_lora.safetensors",
    "pec/normalization.json",
    "encoding.json",
}
PRIVATE_MARKERS = ("/" + "data/users/", "/" + "home/", "mamasynth_" + "project")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def validate_sources(stage: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for relative, expected in EXPECTED_SOURCES.items():
        path = stage / relative
        if not path.is_file():
            raise FileNotFoundError(f"required challenge artifact is missing: {path}")
        size = path.stat().st_size
        digest = sha256(path)
        if size != expected["bytes"] or digest != expected["sha256"]:
            raise RuntimeError(
                f"artifact contract mismatch for {relative}\n"
                f"  expected: {expected['bytes']} bytes, {expected['sha256']}\n"
                f"  observed: {size} bytes, {digest}\n"
                "Refusing to package a different checkpoint."
            )
        records[relative] = {
            "source_bytes": size,
            "source_sha256": digest,
        }

    with safe_open(
        stage / "lora/easycontrol_lora.safetensors",
        framework="pt",
        device="cpu",
    ) as handle:
        keys = list(handle.keys())
    if len(keys) != 208:
        raise RuntimeError(f"expected 208 LoRA tensors, found {len(keys)}")
    return records


def portable_config(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    result.setdefault("experiment", {})["output_dir"] = "outputs/pec_predictor"
    data = result.setdefault("data", {})
    data["train_jsonl"] = "data/processed/predictor/train.jsonl"
    data["val_jsonl"] = "data/processed/predictor/yunnan_val20_multislice.jsonl"
    data["cache_dir"] = "outputs/pec_predictor/cache"
    return result


def save_portable_config(source: Path, destination: Path) -> None:
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    destination.write_text(
        yaml.safe_dump(portable_config(config), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def save_portable_prompt(source: Path, destination: Path) -> None:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "prompt_embeds" not in payload:
        raise RuntimeError("unexpected fixed-prompt checkpoint structure")
    embeds = payload["prompt_embeds"]
    if tuple(embeds.shape) != (1, 512, 12288) or embeds.dtype != torch.bfloat16:
        raise RuntimeError(
            f"unexpected prompt tensor: shape={tuple(embeds.shape)}, dtype={embeds.dtype}"
        )
    payload = dict(payload)
    payload["source"] = (
        f"{BASE_MODEL} text-encoder stack; archived fixed challenge prompt"
    )
    torch.save(payload, destination)


def save_portable_predictor(source: Path, destination: Path) -> None:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model" not in payload or "config" not in payload:
        raise RuntimeError("unexpected PEC predictor checkpoint structure")
    if len(payload["model"]) != 58:
        raise RuntimeError(f"expected 58 PEC tensors, found {len(payload['model'])}")
    payload = dict(payload)
    payload["config"] = portable_config(payload["config"])
    torch.save(payload, destination)


def iter_strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from iter_strings(key)
            yield from iter_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from iter_strings(item)


def assert_portable_release(output: Path) -> None:
    for path in output.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() in {".md", ".json", ".yaml", ".txt"} or path.name == "SHA256SUMS":
            text = path.read_text(encoding="utf-8")
            for marker in PRIVATE_MARKERS:
                if marker in text:
                    raise RuntimeError(f"private path marker in release file: {path.name}")

    for relative in ("prompt/prompt_da_peakpost_bf16.pt", "pec/checkpoint_best.pt"):
        payload = torch.load(output / relative, map_location="cpu", weights_only=False)
        for value in iter_strings(payload):
            if any(marker in value for marker in PRIVATE_MARKERS):
                raise RuntimeError(f"private path marker in checkpoint metadata: {relative}")

    forbidden = list(output.glob("flux/**")) + list(output.glob("**/*fp8*"))
    if forbidden:
        raise RuntimeError("base-model or FP8 files entered the release stage")
    total = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    if total > 300 * 1024 * 1024:
        raise RuntimeError(f"release unexpectedly exceeds 300 MiB: {human_bytes(total)}")


def render_template(path: Path, repo_id: str) -> str:
    return path.read_text(encoding="utf-8").replace("{{REPO_ID}}", repo_id)


def build_release(stage: Path, output: Path, repo_id: str, template_dir: Path) -> None:
    source_records = validate_sources(stage)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"output directory is not empty: {output}\n"
            "Use a new directory so an old or partial release cannot be mixed in."
        )
    output.mkdir(parents=True, exist_ok=True)
    for relative in ("lora/easycontrol_lora.safetensors", "pec/normalization.json", "encoding.json"):
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(stage / relative, destination)

    (output / "prompt").mkdir(parents=True, exist_ok=True)
    (output / "pec").mkdir(parents=True, exist_ok=True)
    save_portable_prompt(
        stage / "prompt/prompt_da_peakpost_bf16.pt",
        output / "prompt/prompt_da_peakpost_bf16.pt",
    )
    save_portable_predictor(
        stage / "pec/checkpoint_best.pt",
        output / "pec/checkpoint_best.pt",
    )
    save_portable_config(stage / "pec/config.yaml", output / "pec/config.yaml")

    (output / "README.md").write_text(
        render_template(template_dir / "README.md", repo_id), encoding="utf-8"
    )
    shutil.copy2(template_dir / "TERMS.md", output / "TERMS.md")
    if (template_dir / "assets").is_dir():
        shutil.copytree(template_dir / "assets", output / "assets")

    artifact_files: dict[str, dict[str, Any]] = {}
    for relative, source_record in source_records.items():
        released = output / relative
        artifact_files[relative] = {
            **source_record,
            "release_bytes": released.stat().st_size,
            "release_sha256": sha256(released),
            "metadata_sanitized": relative
            in {
                "prompt/prompt_da_peakpost_bf16.pt",
                "pec/checkpoint_best.pt",
                "pec/config.yaml",
            },
        }
        if relative in UNCHANGED and (
            artifact_files[relative]["source_sha256"]
            != artifact_files[relative]["release_sha256"]
        ):
            raise RuntimeError(f"unchanged artifact was modified: {relative}")

    manifest = {
        "schema_version": 1,
        "release": "pec-breast-mri-vce-challenge",
        "repository": repo_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "paper": "https://arxiv.org/abs/2608.03612",
        "code": "https://github.com/tanlei0/pec-breast-mri-vce",
        "base_model": BASE_MODEL,
        "base_model_included": False,
        "runtime_precision": "BF16 adapter and prompt; no quantized base weights",
        "lora_checkpoint_step": 3156,
        "pec_predictor_epoch": 16,
        "artifacts": artifact_files,
        "notes": [
            "Model tensors are unchanged from the final challenge artifacts.",
            "Only local path metadata in the prompt, PEC checkpoint, and PEC YAML was made portable.",
            "No medical images, FLUX.2 base weights, VAE, text encoder, or FP8 transformer are included.",
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    checksum_lines = []
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        if path.name == "SHA256SUMS":
            continue
        checksum_lines.append(f"{sha256(path)}  {path.relative_to(output).as_posix()}")
    (output / "SHA256SUMS").write_text(
        "\n".join(checksum_lines) + "\n", encoding="utf-8"
    )

    assert_portable_release(output)
    total = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print(f"Prepared {len(checksum_lines) + 1} files ({human_bytes(total)}) in {output}")
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        print(f"  {human_bytes(path.stat().st_size):>10}  {path.relative_to(output)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-stage", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--repo-id", default="<namespace>/pec-breast-mri-vce")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate source hashes and print the selected files without writing",
    )
    args = parser.parse_args()

    stage = args.source_stage.expanduser().resolve()
    records = validate_sources(stage)
    print("Final challenge artifact contract: PASS")
    for relative, record in records.items():
        print(
            f"  {human_bytes(record['source_bytes']):>10}  "
            f"{record['source_sha256']}  {relative}"
        )
    if stage.joinpath("flux").exists():
        print("  excluded: flux/ (base model, VAE, scheduler, and quantized transformer)")
    if args.dry_run:
        return
    if args.output_dir is None:
        parser.error("--output-dir is required unless --dry-run is used")

    root = Path(__file__).resolve().parents[1]
    build_release(
        stage=stage,
        output=args.output_dir.expanduser().resolve(),
        repo_id=args.repo_id,
        template_dir=root / "release" / "huggingface",
    )


if __name__ == "__main__":
    main()

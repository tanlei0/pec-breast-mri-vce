#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import SimpleITK as sitk
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from flux2_easycontrol.dataset import resolve_records
from flux2_easycontrol.mha_io import (
    load_window,
    shrink_dynamic_high,
    write_prediction_mha,
    write_prediction_mha_dynamic,
    write_prediction_mha_dynamic_hybrid,
    write_prediction_mha_dynamic_shrinkage,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FLUX.2 Klein EasyControl-style inference on MAMA JSONL and write MHA.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--metadata-jsonl", type=Path, default=None)
    parser.add_argument(
        "--pretrained-model",
        default="black-forest-labs/FLUX.2-klein-base-9B",
        help="Hugging Face model ID or local FLUX.2 [klein] Base 9B directory.",
    )
    parser.add_argument("--lora-dir", type=Path, default=None)
    parser.add_argument("--lora-weight-name", default="easycontrol_lora.safetensors")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--network-alpha", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-png-dir", type=Path, default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument(
        "--prompt-embedding",
        type=Path,
        default=None,
        help="Optional released fixed prompt .pt; bypasses text encoding and reproduces the challenge conditioning.",
    )
    parser.add_argument("--prompt-column", default="caption")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-id", action="append", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--text-encoder-out-layers", type=int, nargs="+", default=[9, 18, 27])
    parser.add_argument("--cpu-offload", action="store_true")
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument(
        "--force-extract-every-step",
        action="store_true",
        help="Diagnostic mode: include condition tokens and extract reference K/V on every denoising step.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Validate data, PEC highs, LoRA, and prompt payload, then exit before loading FLUX.2.")
    parser.add_argument(
        "--decode-mode",
        choices=["fixed_window", "pec_q99p99_pred", "pec_q99p99_oracle", "pec_target_max_oracle"],
        default="fixed_window",
        help="How generated PNGs are decoded back to MHA.",
    )
    parser.add_argument(
        "--pec-predictions-csv",
        type=Path,
        default=None,
        help="Optional CSV with per-case predicted highs. Prepared PEC JSONL may instead contain pec_pred_high.",
    )
    parser.add_argument("--pec-target-name", default="q99p99")
    parser.add_argument("--pec-gamma", type=float, default=2.2)
    parser.add_argument("--hybrid-decode", action="store_true",
                        help="Decode with the hybrid contract (fixed core + adaptive tail) instead of full-range dynamic.")
    parser.add_argument("--hybrid-core", type=float, default=6.0)
    parser.add_argument("--hybrid-split", type=float, default=0.5)
    parser.add_argument("--shrinkage-decode", action="store_true",
                        help="Decode with shrinkage-PEC: log span' = lambda*log span + (1-lambda)*log s0.")
    parser.add_argument("--shrinkage-s0", type=float, default=25.99)
    parser.add_argument("--shrinkage-lambda", type=float, default=0.5)
    return parser.parse_args()


def dtype_from_arg(value: str) -> torch.dtype:
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[value]


def prompt_for_record(record: dict, *, prompt_column: str, fallback: str | None) -> str:
    if fallback:
        return fallback
    value = record.get(prompt_column)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{record.get('case_id')}: missing prompt column {prompt_column!r}")
    return value.strip()


def load_fixed_prompt_payload(path: Path | None) -> dict | None:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or not isinstance(payload.get("prompt_embeds"), torch.Tensor):
        raise ValueError(f"{path}: expected a prompt_embeds tensor payload")
    embeds = payload["prompt_embeds"]
    if embeds.ndim != 3 or embeds.shape[0] != 1:
        raise ValueError(f"unexpected fixed prompt shape: {tuple(embeds.shape)}")
    return payload


def read_mha_array(path: str | Path) -> np.ndarray:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    if array.ndim > 2:
        array = np.squeeze(array)
    if array.ndim != 2:
        raise ValueError(f"{path}: expected 2-D after squeeze, got {array.shape}")
    return array.astype(np.float32)


def finite_values(array: np.ndarray) -> np.ndarray:
    values = array[np.isfinite(array)].astype(np.float64)
    if values.size == 0:
        raise ValueError("array has no finite values")
    return values


def load_pec_highs(path: Path, target_name: str) -> dict[str, float]:
    import csv

    preferred = f"{target_name}_pred_high"
    columns = [preferred, "pred_high", "high_pred", "q99p99_pred_high"]
    out: dict[str, float] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            case_id = str(row.get("case_id") or "").strip()
            if not case_id:
                continue
            for column in columns:
                if row.get(column) not in (None, ""):
                    out[case_id] = float(row[column])
                    break
            else:
                raise KeyError(f"{path}: no predicted high column among {columns}")
    if not out:
        raise ValueError(f"no PEC predictions read from {path}")
    return out


def resolve_dynamic_decode_bounds(
    record: dict,
    *,
    decode_mode: str,
    pec_highs: dict[str, float] | None,
) -> tuple[float, float]:
    pre = read_mha_array(record["input_mha"])
    low = float(np.min(finite_values(pre)))
    if decode_mode == "pec_q99p99_pred":
        case_id = str(record["case_id"])
        if pec_highs is not None and case_id in pec_highs:
            return low, float(pec_highs[case_id])
        if record.get("pec_pred_high") is not None:
            return low, float(record["pec_pred_high"])
        raise KeyError(f"{case_id}: missing PEC predicted high in CSV and JSONL")

    target = read_mha_array(record["target_mha"])
    target_values = finite_values(target)
    if decode_mode == "pec_q99p99_oracle":
        return low, float(np.percentile(target_values, 99.99))
    if decode_mode == "pec_target_max_oracle":
        return low, float(np.max(target_values))
    raise ValueError(f"unsupported dynamic decode mode: {decode_mode}")


@torch.no_grad()
def generate_force_extract_every_step(
    pipe: Flux2KleinKVPipeline,
    *,
    image: Image.Image,
    prompt: str | None,
    prompt_embeds: torch.Tensor | None,
    height: int,
    width: int,
    num_inference_steps: int,
    max_sequence_length: int,
    text_encoder_out_layers: tuple[int, ...],
    generator: torch.Generator,
) -> Image.Image:
    """Mirror the KV pipeline, but recompute condition K/V instead of reusing cache."""
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    from diffusers.pipelines.flux2.pipeline_flux2_klein_kv import retrieve_timesteps

    pipe.check_inputs(
        prompt=prompt,
        height=height,
        width=width,
        prompt_embeds=prompt_embeds,
        callback_on_step_end_tensor_inputs=["latents"],
    )
    pipe._attention_kwargs = None
    pipe._current_timestep = None
    pipe._interrupt = False

    batch_size = 1
    num_images_per_prompt = 1
    # With a device_map-quantized transformer, pipe._execution_device can mis-resolve
    # to CPU; prefer the transformer's actual CUDA parameter device when available.
    _param_device = next((p.device for p in pipe.transformer.parameters()), None)
    if _param_device is not None and _param_device.type == "cuda":
        device = _param_device
    else:
        device = pipe._execution_device

    prompt_embeds, text_ids = pipe.encode_prompt(
        prompt=prompt,
        prompt_embeds=prompt_embeds,
        device=device,
        num_images_per_prompt=num_images_per_prompt,
        max_sequence_length=max_sequence_length,
        text_encoder_out_layers=text_encoder_out_layers,
    )

    pipe.image_processor.check_image_input(image)
    image_width, image_height = image.size
    if image_width * image_height > 1024 * 1024:
        image = pipe.image_processor._resize_to_target_area(image, 1024 * 1024)
        image_width, image_height = image.size

    multiple_of = pipe.vae_scale_factor * 2
    image_width = (image_width // multiple_of) * multiple_of
    image_height = (image_height // multiple_of) * multiple_of
    condition_image = pipe.image_processor.preprocess(
        image,
        height=image_height,
        width=image_width,
        resize_mode="crop",
    )

    num_channels_latents = pipe.transformer.config.in_channels // 4
    latents, latent_ids = pipe.prepare_latents(
        batch_size=batch_size * num_images_per_prompt,
        num_latents_channels=num_channels_latents,
        height=height,
        width=width,
        dtype=prompt_embeds.dtype,
        device=device,
        generator=generator,
        latents=None,
    )
    image_latents, image_latent_ids = pipe.prepare_image_latents(
        images=[condition_image],
        batch_size=batch_size * num_images_per_prompt,
        generator=generator,
        device=device,
        dtype=pipe.vae.dtype,
    )

    sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
    if hasattr(pipe.scheduler.config, "use_flow_sigmas") and pipe.scheduler.config.use_flow_sigmas:
        sigmas = None
    mu = compute_empirical_mu(image_seq_len=latents.shape[1], num_steps=num_inference_steps)
    timesteps, num_inference_steps = retrieve_timesteps(
        pipe.scheduler,
        num_inference_steps,
        device,
        sigmas=sigmas,
        mu=mu,
    )

    pipe._num_timesteps = len(timesteps)
    pipe.scheduler.set_begin_index(0)

    with pipe.progress_bar(total=num_inference_steps) as progress_bar:
        for i, t in enumerate(timesteps):
            if pipe.interrupt:
                continue

            pipe._current_timestep = t
            timestep = t.expand(latents.shape[0]).to(latents.dtype)
            latent_model_input = torch.cat([image_latents, latents], dim=1).to(pipe.transformer.dtype)
            latent_image_ids = torch.cat([image_latent_ids, latent_ids], dim=1)

            noise_pred, kv_cache = pipe.transformer(
                hidden_states=latent_model_input,
                timestep=timestep / 1000,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=latent_image_ids,
                joint_attention_kwargs=pipe.attention_kwargs,
                return_dict=False,
                kv_cache_mode="extract",
                num_ref_tokens=image_latents.shape[1],
            )
            if kv_cache is not None:
                kv_cache.clear()

            latents_dtype = latents.dtype
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if latents.dtype != latents_dtype and torch.backends.mps.is_available():
                latents = latents.to(latents_dtype)
            progress_bar.update()

    pipe._current_timestep = None
    latents = pipe._unpack_latents_with_ids(latents, latent_ids)

    latents_bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
    latents_bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        latents.device,
        latents.dtype,
    )
    latents = latents * latents_bn_std + latents_bn_mean
    latents = pipe._unpatchify_latents(latents)
    image_tensor = pipe.vae.decode(latents, return_dict=False)[0]
    image_out = pipe.image_processor.postprocess(image_tensor, output_type="pil")[0]
    pipe.maybe_free_model_hooks()
    return image_out


def main() -> int:
    args = parse_args()
    if args.hybrid_decode and args.shrinkage_decode:
        raise ValueError("--hybrid-decode and --shrinkage-decode are mutually exclusive")
    metadata_jsonl = args.metadata_jsonl or args.dataset_dir / "val.jsonl"
    records = resolve_records(metadata_jsonl, limit=args.limit, case_ids=args.case_id)
    for record in records:
        case_id = str(record.get("case_id", "<unknown>"))
        for key in ("source", "input_mha"):
            if not record.get(key) or not Path(record[key]).is_file():
                raise FileNotFoundError(f"{case_id}: missing {key}={record.get(key)}")
        if args.decode_mode == "pec_q99p99_pred" and args.pec_predictions_csv is None and record.get("pec_pred_high") is None:
            raise KeyError(f"{case_id}: predicted PEC decode requires pec_pred_high or --pec-predictions-csv")
        if args.prompt_embedding is None:
            prompt_for_record(record, prompt_column=args.prompt_column, fallback=args.prompt)
        with Image.open(record["source"]) as source_image:
            source_image.load()
            expected_canvas = tuple(int(value) for value in record.get("canvas_shape", [args.height, args.width]))
            if source_image.size != (expected_canvas[1], expected_canvas[0]):
                raise ValueError(
                    f"{case_id}: source PNG size {source_image.size} != canvas "
                    f"{(expected_canvas[1], expected_canvas[0])}"
                )
        input_array = read_mha_array(record["input_mha"])
        finite_values(input_array)
        if record.get("original_shape") is not None:
            expected_shape = tuple(int(value) for value in record["original_shape"])
            if tuple(input_array.shape) != expected_shape:
                raise ValueError(
                    f"{case_id}: input MHA shape {input_array.shape} != original_shape {expected_shape}"
                )
    window = load_window(args.dataset_dir) if args.decode_mode == "fixed_window" else None
    pec_highs = load_pec_highs(args.pec_predictions_csv, args.pec_target_name) if args.pec_predictions_csv else None
    if args.decode_mode == "pec_q99p99_pred" and pec_highs is not None:
        missing_highs = sorted(str(record["case_id"]) for record in records if str(record["case_id"]) not in pec_highs and record.get("pec_pred_high") is None)
        if missing_highs:
            raise KeyError(f"missing PEC highs for {missing_highs[:20]}")
    if args.decode_mode != "fixed_window":
        for record in records:
            case_id = str(record["case_id"])
            low, high = resolve_dynamic_decode_bounds(
                record,
                decode_mode=args.decode_mode,
                pec_highs=pec_highs,
            )
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                raise ValueError(f"{case_id}: invalid PEC bounds low={low}, high={high}")
    prompt_payload = load_fixed_prompt_payload(args.prompt_embedding)
    if args.lora_dir is not None:
        lora_path = args.lora_dir / args.lora_weight_name
        if not lora_path.is_file():
            raise FileNotFoundError(lora_path)
    if args.validate_only:
        print(
            f"[preflight] validated {len(records)} inference records; "
            f"prompt_embedding={args.prompt_embedding is not None}; lora={args.lora_dir is not None}"
        )
        return 0

    # Validation above intentionally does not require the FLUX.2 Diffusers fork.
    from diffusers import Flux2KleinKVPipeline
    from flux2_easycontrol.easycontrol_processors import load_easycontrol_processors

    dtype = dtype_from_arg(args.dtype)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")

    # Optional weight quantization for submission-parity validation (bf16 vs int8 vs fp8).
    # Set via env so callers/orchestrators don't need new CLI plumbing.
    quant = os.environ.get("MAMA_INFER_QUANTIZATION", "none").lower()
    int8_aliases = {"bnb-int8", "int8", "8bit"}
    fp8_aliases = {"fp8", "float8", "torchao-fp8"}
    is_quant = quant in int8_aliases | fp8_aliases
    print(f"[info] loading FLUX.2 KV pipeline from {args.pretrained_model} (quant={quant})")
    if is_quant:
        from diffusers import Flux2Transformer2DModel
        tkw = {"torch_dtype": dtype, "device_map": {"": args.device}}
        if quant in int8_aliases:
            from diffusers import BitsAndBytesConfig
            tkw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            from diffusers import TorchAoConfig
            from torchao.quantization import Float8WeightOnlyConfig
            tkw["quantization_config"] = TorchAoConfig(Float8WeightOnlyConfig())
        transformer = Flux2Transformer2DModel.from_pretrained(
            str(args.pretrained_model), subfolder="transformer", **tkw
        )
        pipe = Flux2KleinKVPipeline.from_pretrained(
            str(args.pretrained_model), transformer=transformer, torch_dtype=dtype
        )
    else:
        pipe = Flux2KleinKVPipeline.from_pretrained(str(args.pretrained_model), torch_dtype=dtype)
    if args.lora_dir is not None:
        lora_path = args.lora_dir / args.lora_weight_name
        print(f"[info] loading formal EasyControl LoRA from {lora_path}")
        missing, unexpected = load_easycontrol_processors(
            pipe.transformer,
            lora_path,
            rank=args.rank,
            network_alpha=args.network_alpha,
        )
        if missing or unexpected:
            print(f"[warn] EasyControl load missing={len(missing)} unexpected={len(unexpected)}", file=sys.stderr)

    if args.cpu_offload:
        pipe.enable_model_cpu_offload()
    elif is_quant:
        # Quantized transformer is already on-device via device_map; pipe.to() would
        # conflict. Move every other module (vae, qwen3 text_encoder, ...) and the
        # bf16 LoRA processors to the GPU explicitly.
        for _name, _module in pipe.components.items():
            if _name != "transformer" and isinstance(_module, torch.nn.Module):
                _module.to(args.device)
        for proc in pipe.transformer.attn_processors.values():
            if isinstance(proc, torch.nn.Module):
                proc.to(device=args.device, dtype=dtype)
        # device_map-quantized pipelines mis-report pipe.device/_execution_device as
        # cpu (vae has no accelerate hook -> falls back to a cpu self.device), which
        # breaks latent/generator placement. Pin the execution device to the GPU.
        _exec_dev = torch.device(args.device)

        class _DevicePinnedPipe(type(pipe)):
            @property
            def _execution_device(self):
                return _exec_dev

        pipe.__class__ = _DevicePinnedPipe
    else:
        pipe.to(args.device)

    fixed_prompt_embeds = None
    fixed_prompt_text = None
    prompt_max_sequence_length = args.max_sequence_length
    prompt_text_encoder_layers = tuple(args.text_encoder_out_layers)
    if prompt_payload is not None:
        fixed_prompt_embeds = prompt_payload["prompt_embeds"]
        prompt_max_sequence_length = int(prompt_payload.get("max_sequence_length", args.max_sequence_length))
        prompt_text_encoder_layers = tuple(prompt_payload.get("text_encoder_out_layers", args.text_encoder_out_layers))
        fixed_prompt_text = str(prompt_payload.get("prompt") or "released fixed challenge prompt")
        fixed_prompt_embeds = fixed_prompt_embeds.to(device=pipe._execution_device, dtype=dtype)
        print(f"[info] loaded fixed prompt embedding from {args.prompt_embedding}")
    if args.disable_progress:
        pipe.set_progress_bar_config(disable=True)
    if args.guidance_scale != 4.0:
        print(
            "[warn] Flux2KleinKVPipeline does not expose guidance_scale; "
            f"received {args.guidance_scale}, ignored for KV inference.",
            file=sys.stderr,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_png_dir is not None:
        args.save_png_dir.mkdir(parents=True, exist_ok=True)

    generator_device = args.device if args.device.startswith("cuda") and not args.cpu_offload else "cpu"
    generator = torch.Generator(generator_device).manual_seed(args.seed)
    manifest = []

    for index, record in enumerate(records, start=1):
        case_id = str(record["case_id"])
        out_path = args.output_dir / f"{case_id}.mha"
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {out_path} exists")
            continue

        source_image = Image.open(record["source"]).convert("RGB")
        prompt = fixed_prompt_text or prompt_for_record(record, prompt_column=args.prompt_column, fallback=args.prompt)
        prompt_for_pipeline = None if fixed_prompt_embeds is not None else prompt
        if args.force_extract_every_step:
            image = generate_force_extract_every_step(
                pipe,
                image=source_image,
                prompt=prompt_for_pipeline,
                prompt_embeds=fixed_prompt_embeds,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                max_sequence_length=prompt_max_sequence_length,
                text_encoder_out_layers=prompt_text_encoder_layers,
                generator=generator,
            )
        else:
            image = pipe(
                image=source_image,
                prompt=prompt_for_pipeline,
                prompt_embeds=fixed_prompt_embeds,
                height=args.height,
                width=args.width,
                num_inference_steps=args.num_inference_steps,
                max_sequence_length=prompt_max_sequence_length,
                text_encoder_out_layers=prompt_text_encoder_layers,
                generator=generator,
            ).images[0]

        if args.save_png_dir is not None:
            image.save(args.save_png_dir / f"{case_id}.png")
        manifest_row = {
            "case_id": case_id,
            "output_mha": str(out_path),
            "source": record["source"],
            "prompt": prompt,
            "prompt_embedding": str(args.prompt_embedding) if args.prompt_embedding else None,
        }
        if args.decode_mode == "fixed_window":
            if window is None:
                raise RuntimeError("fixed_window decode requires an intensity window")
            write_prediction_mha(image, output_path=out_path, record=record, window=window)
            manifest_row["decode_mode"] = "fixed_window"
        else:
            low, high = resolve_dynamic_decode_bounds(record, decode_mode=args.decode_mode, pec_highs=pec_highs)
            mode_label = args.decode_mode
            if args.hybrid_decode:
                write_prediction_mha_dynamic_hybrid(
                    image,
                    output_path=out_path,
                    record=record,
                    low=low,
                    high=high,
                    core=args.hybrid_core,
                    split=args.hybrid_split,
                    gamma=args.pec_gamma,
                )
                mode_label = f"{args.decode_mode}+hybrid_C{args.hybrid_core:g}_s{args.hybrid_split:g}"
            elif args.shrinkage_decode:
                high_shrunk = shrink_dynamic_high(
                    low=low,
                    high=high,
                    s0=args.shrinkage_s0,
                    lam=args.shrinkage_lambda,
                )
                write_prediction_mha_dynamic_shrinkage(
                    image,
                    output_path=out_path,
                    record=record,
                    low=low,
                    high=high,
                    s0=args.shrinkage_s0,
                    lam=args.shrinkage_lambda,
                    gamma=args.pec_gamma,
                )
                mode_label = (
                    f"{args.decode_mode}+shrinkage_s0{args.shrinkage_s0:g}"
                    f"_lam{args.shrinkage_lambda:g}"
                )
                manifest_row.update(
                    {
                        "decode_high_shrunk": high_shrunk,
                        "shrinkage_s0": args.shrinkage_s0,
                        "shrinkage_lambda": args.shrinkage_lambda,
                    }
                )
            else:
                write_prediction_mha_dynamic(
                    image,
                    output_path=out_path,
                    record=record,
                    low=low,
                    high=high,
                    gamma=args.pec_gamma,
                )
            manifest_row.update({"decode_mode": mode_label, "decode_low": low, "decode_high": high})
        manifest.append(manifest_row)
        print(f"[info] wrote {index}/{len(records)} {out_path}")

        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    manifest_path = args.output_dir / "flux2_inference_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

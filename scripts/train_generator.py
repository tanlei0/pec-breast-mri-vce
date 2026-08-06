#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from flux2_easycontrol.dataset import MamaEasyControlJsonlDataset, collate_mama_easycontrol


def config_defaults(path: Path) -> dict[str, object]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"generator config is not a mapping: {path}")
    model = config.get("model", {})
    data = config.get("data", {})
    training = config.get("training", {})
    mapping: dict[str, object] = {
        "pretrained_model": model.get("pretrained_model"),
        "image_size": model.get("image_size"),
        "rank": model.get("rank"),
        "network_alpha": model.get("network_alpha"),
        "lora_dropout": model.get("lora_dropout"),
        "text_encoder_out_layers": model.get("text_encoder_out_layers"),
        "train_jsonl": Path(data["train_jsonl"]) if data.get("train_jsonl") else None,
        "prompt_column": data.get("prompt_column"),
        "mask_column": data.get("mask_column"),
        "seed": training.get("seed"),
        "num_train_epochs": training.get("epochs"),
        "learning_rate": training.get("learning_rate"),
        "train_batch_size": training.get("train_batch_size_per_gpu"),
        "gradient_accumulation_steps": training.get("gradient_accumulation_steps"),
        "mixed_precision": training.get("mixed_precision"),
        "gradient_checkpointing": training.get("gradient_checkpointing"),
        "roi_loss_lambda": training.get("roi_loss_lambda"),
        "roi_loss_normalize": training.get("roi_loss_normalize"),
        "caption_dropout_prob": training.get("caption_dropout_probability"),
        "lr_scheduler": training.get("scheduler"),
        "lr_warmup_steps": training.get("warmup_steps"),
        "train_mu_reference_steps": training.get("train_mu_reference_steps"),
        "checkpointing_epochs": training.get("checkpointing_epochs"),
        "checkpointing_start_steps": training.get("checkpointing_start_steps"),
        "report_to": training.get("report_to"),
    }
    return {key: value for key, value in mapping.items() if value is not None}


def parse_args() -> argparse.Namespace:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=None, help="YAML defaults; explicit CLI arguments take precedence.")
    preliminary, _ = pre_parser.parse_known_args()
    parser = argparse.ArgumentParser(
        description="Train the FLUX.2 9B PEC reference-conditioning adapter on paired MAMA PNGs.",
        parents=[pre_parser],
    )
    parser.add_argument(
        "--pretrained-model",
        default="black-forest-labs/FLUX.2-klein-base-9B",
        help="Hugging Face model ID or local FLUX.2 [klein] Base 9B directory.",
    )
    parser.add_argument("--train-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true", help="Validate every record/image and exit before loading FLUX.2.")
    parser.add_argument("--validate-images", action="store_true", help="Decode every input image during normal preflight, not only check paths.")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--prompt-column", default="caption")
    parser.add_argument("--mask-column", default="mask")
    parser.add_argument("--contra-mask-column", default=None,
                        help="Optional JSONL column with contralateral mirror mask PNGs for ROI-stat loss.")
    parser.add_argument("--caption-dropout-prob", type=float, default=0.1)
    parser.add_argument("--roi-loss-lambda", type=float, default=4.0)
    parser.add_argument("--roi-loss-normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--network-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--adam-weight-decay", type=float, default=1e-4)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-train-steps", type=int, default=None)
    parser.add_argument("--checkpointing-steps", type=int, default=250)
    parser.add_argument("--checkpointing-epochs", type=float, default=None)
    parser.add_argument("--checkpointing-start-steps", type=int, default=0)
    parser.add_argument("--dataloader-num-workers", type=int, default=4)
    parser.add_argument("--lr-scheduler", default="constant_with_warmup")
    parser.add_argument("--lr-warmup-steps", type=int, default=100)
    parser.add_argument("--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--gradient-audit-steps",
        type=int,
        default=0,
        help="Audit real per-parameter gradients for the first N optimizer steps (0=off; N>=3).",
    )
    parser.add_argument(
        "--gradient-audit-output",
        type=Path,
        default=None,
        help="JSON output for --gradient-audit-steps (default: OUTPUT_DIR/gradient_audit.json).",
    )
    parser.add_argument("--seed", type=int, default=20260522)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--text-encoder-out-layers", type=int, nargs="+", default=[9, 18, 27])
    parser.add_argument("--weighting-scheme", choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"], default="none")
    parser.add_argument("--logit-mean", type=float, default=0.0)
    parser.add_argument("--logit-std", type=float, default=1.0)
    parser.add_argument("--mode-scale", type=float, default=1.29)
    parser.add_argument(
        "--train-mu-reference-steps",
        type=int,
        default=30,
        help="Reference inference step count used to compute the dynamic-shift mu and dense training sigma range.",
    )
    parser.add_argument(
        "--train-mu",
        type=float,
        default=None,
        help="Explicit training scheduler mu. The sigma range still follows --train-mu-reference-steps.",
    )
    parser.add_argument(
        "--init-lora-dir",
        type=Path,
        default=None,
        help="Optional EasyControl LoRA checkpoint directory or safetensors file to initialize from.",
    )
    parser.add_argument("--init-lora-weight-name", default="easycontrol_lora.safetensors")
    parser.add_argument("--report-to", default="tensorboard")
    # ---- Front-2: decode-aware + asymmetric peak losses (hybrid contract) ----
    parser.add_argument("--decode-loss-lambda", type=float, default=0.0,
                        help="Weight of the decode-space L1 reconstruction term (0 = off).")
    parser.add_argument("--peak-loss-lambda", type=float, default=0.0,
                        help="Weight of the asymmetric intensity-weighted tumor-peak term (0 = off).")
    parser.add_argument("--bg-anchor-lambda", type=float, default=0.0,
                        help="Weight of the background-mean brightness anchor (forbids global over-enhancement).")
    parser.add_argument("--peak-asym-alpha", type=float, default=4.0,
                        help="Under-shoot penalty multiplier for the peak term (>1 penalizes compression).")
    parser.add_argument("--decode-sigma-max", type=float, default=0.6,
                        help="Only apply decode/peak losses on timesteps with sigma below this (x0 estimate reliable).")
    parser.add_argument("--hybrid-core", type=float, default=6.0, help="Hybrid contract core C (z units).")
    parser.add_argument("--hybrid-split", type=float, default=0.5, help="Hybrid contract PNG split fraction s.")
    parser.add_argument("--decode-gamma", type=float, default=2.2)
    parser.add_argument("--decode-high", choices=["learned", "oracle"], default="learned",
                        help="High used to decode z_pred (learned=match inference). z_gt always uses oracle.")
    parser.add_argument("--decode-contract", choices=["hybrid", "pec"], default="hybrid",
                        help="Decode contract for the decode-aware/peak losses (pec=full-range, hybrid=fixed-core+tail).")
    parser.add_argument("--roi-stat-loss-lambda", type=float, default=0.0,
                        help="Weight of the case-matched tumor ROI statistics loss (0 = off).")
    parser.add_argument("--roi-stat-pre-delta-weight", type=float, default=1.0,
                        help="Component weight for tumor enhancement-over-pre matching.")
    parser.add_argument("--roi-stat-contra-weight", type=float, default=0.5,
                        help="Component weight for tumor-vs-contralateral conspicuity matching.")
    parser.add_argument("--roi-stat-grad-weight", type=float, default=0.0,
                        help="Component weight for optional tumor gradient-energy matching.")
    parser.add_argument("--roi-stat-delta-min", type=float, default=0.5,
                        help="Minimum denominator for normalized ROI-stat scalar residuals.")
    if preliminary.config is not None:
        parser.set_defaults(**config_defaults(preliminary.config))
    args = parser.parse_args()
    if args.train_jsonl is None:
        parser.error("--train-jsonl is required unless provided by --config")
    return args


def validate_training_dataset(dataset: MamaEasyControlJsonlDataset, args: argparse.Namespace, *, decode_all: bool) -> dict[str, int]:
    missing: list[str] = []
    mask_required = args.roi_loss_lambda > 0
    contra_required = args.roi_stat_loss_lambda > 0 and normalize_optional_column(args.contra_mask_column) is not None
    for index, record in enumerate(dataset.records):
        case_id = str(record.get("case_id", index))
        for key in ("source", "target"):
            value = record.get(key)
            if not value or not Path(value).is_file():
                missing.append(f"{case_id}: {key}={value}")
        prompt = record.get(args.prompt_column)
        if not isinstance(prompt, str) or not prompt.strip():
            missing.append(f"{case_id}: prompt column {args.prompt_column!r} is empty")
        if mask_required:
            value = record.get(args.mask_column)
            if not value or not Path(value).is_file():
                missing.append(f"{case_id}: required ROI mask {args.mask_column}={value}")
        if contra_required:
            value = record.get(args.contra_mask_column)
            if not value or not Path(value).is_file():
                missing.append(f"{case_id}: required contralateral mask {args.contra_mask_column}={value}")
    if missing:
        preview = "\n".join(missing[:20])
        suffix = f"\n... and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise FileNotFoundError(f"training data validation failed:\n{preview}{suffix}")
    if decode_all:
        for index in range(len(dataset)):
            dataset[index]
    return {"records": len(dataset), "decoded": len(dataset) if decode_all else 0}


def dtype_from_accelerator(accelerator: Accelerator) -> torch.dtype:
    if accelerator.mixed_precision == "fp16":
        return torch.float16
    if accelerator.mixed_precision == "bf16":
        return torch.bfloat16
    return torch.float32


def retrieve_latents(encoder_output: object) -> torch.Tensor:
    if hasattr(encoder_output, "latent_dist"):
        return encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("Could not access latents of VAE encoder output")


def encode_flux2_image_latents(pipe: Flux2KleinKVPipeline, images: torch.Tensor) -> torch.Tensor:
    latents = retrieve_latents(pipe.vae.encode(images))
    latents = pipe._patchify_latents(latents)
    bn_mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(latents.device, latents.dtype)
    bn_std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(
        latents.device, latents.dtype
    )
    return (latents - bn_mean) / bn_std


def vae_latent_bn(pipe: Flux2KleinKVPipeline, device, dtype):
    mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    std = torch.sqrt(pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps).to(device, dtype)
    return mean, std


def decode_latents_to_pngnorm(pipe: Flux2KleinKVPipeline, latents_norm: torch.Tensor, weight_dtype) -> torch.Tensor:
    """latents_norm (B,C,Hp,Wp, bn-normalized, unpacked) -> grayscale png_frac in [0,1] (B,1,H,W). Grad flows."""
    mean, std = vae_latent_bn(pipe, latents_norm.device, latents_norm.dtype)
    lat = latents_norm * std + mean
    lat = pipe._unpatchify_latents(lat)
    image = pipe.vae.decode(lat.to(weight_dtype), return_dict=False)[0]  # ~[-1,1]
    png = (image.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    return png.mean(dim=1, keepdim=True)


def pec_decode_torch(pf: torch.Tensor, low, high, gamma: float) -> torch.Tensor:
    """Full-range PEC decode: z = low + pf**gamma * (high - low). pf in [0,1]; low,high (B,1,1,1)."""
    return low + pf.clamp(0.0, 1.0).pow(gamma) * (high - low)


def hybrid_decode_torch(pf: torch.Tensor, low, C, high, s: float, gamma: float) -> torch.Tensor:
    """Differentiable hybrid contract decode. pf in [0,1] (B,1,H,W); low,high (B,1,1,1); C,s scalars."""
    gl = (pf / max(s, 1e-6)).clamp(0.0, 1.0)
    z_lo = low + gl.pow(gamma) * (C - low)
    gu = ((pf - s) / max(1.0 - s, 1e-6)).clamp(0.0, 1.0)
    z_hi = C + gu.pow(gamma) * (high - C)
    return torch.where(pf <= s, z_lo, z_hi)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    denom = mask.sum(dim=(1, 2, 3)).clamp_min(1e-6)
    mean = (value * mask).sum(dim=(1, 2, 3)) / denom
    valid = (mask.sum(dim=(1, 2, 3)) > 0).float()
    return mean, valid


def tumor_gradient_energy(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dy = value[:, :, 1:, :] - value[:, :, :-1, :]
    dx = value[:, :, :, 1:] - value[:, :, :, :-1]
    gy = F.pad(dy, (0, 0, 0, 1))
    gx = F.pad(dx, (0, 1, 0, 0))
    grad = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return masked_mean(grad, mask)


def get_sigmas(scheduler, timesteps: torch.Tensor, *, n_dim: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    sigmas = scheduler.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = scheduler.timesteps.to(device)
    step_indices = [(schedule_timesteps == timestep).nonzero().item() for timestep in timesteps.to(device)]
    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def prepare_condition_ids(pipe: Flux2KleinKVPipeline, cond_latents: torch.Tensor, batch_size: int) -> torch.Tensor:
    ids = pipe._prepare_image_ids([cond_latents[:1]])
    return ids.repeat(batch_size, 1, 1).to(cond_latents.device)


def sigma_summary(sigmas: torch.Tensor) -> str:
    values = sigmas.detach().float().cpu()
    if values.numel() > 1 and values[-1].item() == 0.0:
        values = values[:-1]
    quantiles = torch.quantile(values, torch.tensor([0.05, 0.5, 0.95]))
    return (
        f"min={values.min().item():.6g}, "
        f"q05={quantiles[0].item():.6g}, "
        f"median={quantiles[1].item():.6g}, "
        f"q95={quantiles[2].item():.6g}, "
        f"max={values.max().item():.6g}"
    )


def normalize_optional_column(value: str | None) -> str | None:
    if value is None:
        return None
    if value.strip().lower() in {"", "none", "null"}:
        return None
    return value


def resolve_lora_weight_path(path: Path, weight_name: str) -> Path:
    return path if path.is_file() else path / weight_name


def write_training_state(
    save_dir: Path,
    *,
    global_step: int,
    current_epoch: float,
    max_train_steps: int,
    steps_per_epoch: int,
    checkpointing_steps: int,
    args: argparse.Namespace,
) -> None:
    state = {
        "global_step": global_step,
        "current_epoch": current_epoch,
        "max_train_steps": max_train_steps,
        "steps_per_epoch": steps_per_epoch,
        "checkpointing_steps": checkpointing_steps,
        "args": vars(args),
    }
    (save_dir / "training_state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = MamaEasyControlJsonlDataset(
        args.train_jsonl,
        image_size=args.image_size,
        prompt_column=args.prompt_column,
        mask_column=normalize_optional_column(args.mask_column),
        contra_mask_column=normalize_optional_column(args.contra_mask_column),
        caption_dropout_prob=args.caption_dropout_prob,
        limit=args.limit,
    )
    validation = validate_training_dataset(dataset, args, decode_all=args.validate_only or args.validate_images)
    print(f"[preflight] validated {validation['records']} records; decoded={validation['decoded']}")
    if args.validate_only:
        return 0

    # Keep the data-only preflight usable without the development FLUX.2 stack.
    from accelerate import Accelerator
    from accelerate.logging import get_logger
    from accelerate.utils import ProjectConfiguration, set_seed
    from diffusers import Flux2KleinKVPipeline
    from diffusers.optimization import get_scheduler
    from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3
    from flux2_easycontrol.easycontrol_processors import (
        install_easycontrol_processors,
        load_easycontrol_processors,
        save_easycontrol_processors,
    )
    from flux2_easycontrol.training_gradient_audit import TrainingGradientAudit

    logger = get_logger(__name__)
    logging_dir = args.output_dir / "logs"
    project_config = ProjectConfiguration(project_dir=str(args.output_dir), logging_dir=str(logging_dir))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to if args.report_to != "none" else None,
        project_config=project_config,
    )

    if args.seed is not None:
        set_seed(args.seed)

    weight_dtype = dtype_from_accelerator(accelerator)
    if accelerator.is_main_process:
        (args.output_dir / "training_args.json").write_text(json.dumps(vars(args), indent=2, default=str), encoding="utf-8")

    logger.info(f"Loading FLUX.2 KV pipeline from {args.pretrained_model}")
    pipe = Flux2KleinKVPipeline.from_pretrained(str(args.pretrained_model), torch_dtype=weight_dtype)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)

    if args.init_lora_dir is not None:
        lora_path = resolve_lora_weight_path(args.init_lora_dir, args.init_lora_weight_name)
        if not lora_path.exists():
            raise FileNotFoundError(f"Missing init EasyControl LoRA weights: {lora_path}")
        missing, unexpected = load_easycontrol_processors(
            pipe.transformer,
            lora_path,
            rank=args.rank,
            network_alpha=args.network_alpha,
        )
        if missing or unexpected:
            raise RuntimeError(f"EasyControl init load mismatch: missing={missing}, unexpected={unexpected}")
        logger.info(f"Initialized formal EasyControl LoRA from {lora_path}")
    else:
        install_easycontrol_processors(pipe.transformer, rank=args.rank, network_alpha=args.network_alpha)

    trainable = sum(parameter.numel() for parameter in pipe.transformer.parameters() if parameter.requires_grad)
    logger.info(f"Trainable formal EasyControl parameters: {trainable / 1e6:.2f}M")

    if args.gradient_checkpointing:
        pipe.transformer.enable_gradient_checkpointing()

    pipe.vae.to(accelerator.device, dtype=weight_dtype)
    pipe.text_encoder.to(accelerator.device, dtype=weight_dtype)
    pipe.transformer.to(accelerator.device, dtype=weight_dtype)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    pipe.transformer.train()

    dataloader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_mama_easycontrol,
        num_workers=args.dataloader_num_workers,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in pipe.transformer.parameters() if p.requires_grad],
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    transformer, optimizer, dataloader = accelerator.prepare(
        pipe.transformer,
        optimizer,
        dataloader,
    )
    pipe.transformer = transformer

    gradient_audit = None
    if args.gradient_audit_steps:
        if args.gradient_audit_steps < 3:
            raise ValueError("--gradient-audit-steps must be 0 or >=3")
        audit_output = args.gradient_audit_output or (args.output_dir / "gradient_audit.json")
        gradient_audit = TrainingGradientAudit(
            model=accelerator.unwrap_model(transformer),
            audit_steps=args.gradient_audit_steps,
            output_path=audit_output,
            is_main_process=accelerator.is_main_process,
            seed=args.seed,
            frozen_components={
                "transformer": accelerator.unwrap_model(transformer),
                "vae": pipe.vae,
                "text_encoder": pipe.text_encoder,
            },
        )

    steps_per_epoch = math.ceil(len(dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        max_train_steps = math.ceil(args.num_train_epochs * steps_per_epoch)
        epoch_target = args.num_train_epochs
    else:
        max_train_steps = args.max_train_steps
        epoch_target = max_train_steps / steps_per_epoch
    num_train_epochs = math.ceil(max_train_steps / steps_per_epoch)

    if args.checkpointing_epochs is not None:
        if args.checkpointing_epochs <= 0:
            raise ValueError("--checkpointing-epochs must be positive")
        checkpointing_steps = max(1, round(args.checkpointing_epochs * steps_per_epoch))
    else:
        checkpointing_steps = args.checkpointing_steps

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=max_train_steps * accelerator.num_processes,
    )
    lr_scheduler = accelerator.prepare(lr_scheduler)

    scheduler = copy.deepcopy(pipe.scheduler)
    train_seq_h = args.image_size // (pipe.vae_scale_factor * 2)
    train_seq_w = args.image_size // (pipe.vae_scale_factor * 2)
    if args.train_mu_reference_steps <= 0:
        raise ValueError("--train-mu-reference-steps must be positive")
    if args.train_mu is not None:
        train_mu = float(args.train_mu)
        train_mu_label = "explicit"
    else:
        train_mu = compute_empirical_mu(
            image_seq_len=train_seq_h * train_seq_w,
            num_steps=args.train_mu_reference_steps,
        )
        train_mu_label = f"reference_steps={args.train_mu_reference_steps}"

    train_sigmas = np.linspace(1.0, 1.0 / args.train_mu_reference_steps, scheduler.config.num_train_timesteps)
    train_sigma_label = f"linspace(1, 1/{args.train_mu_reference_steps}, {scheduler.config.num_train_timesteps})"
    if hasattr(scheduler.config, "use_flow_sigmas") and scheduler.config.use_flow_sigmas:
        train_sigmas = None
        train_sigma_label = "scheduler default use_flow_sigmas"

    scheduler.set_timesteps(
        scheduler.config.num_train_timesteps,
        device=accelerator.device,
        sigmas=train_sigmas,
        mu=train_mu,
    )
    logger.info(
        f"  Training scheduler mu = {train_mu:.6g} ({train_mu_label}); "
        f"sigma_grid={train_sigma_label}; "
        f"sigmas: {sigma_summary(scheduler.sigmas)}"
    )

    if accelerator.is_main_process and args.report_to != "none":
        accelerator.init_trackers("flux2_easycontrol", config=vars(args))

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    logger.info("***** Running FLUX.2 EasyControl LoRA training *****")
    logger.info(f"  Num examples = {len(dataset)}")
    logger.info(f"  Target epochs = {epoch_target:.3f}")
    logger.info(f"  Loop epochs = {num_train_epochs}")
    logger.info(f"  Steps per epoch = {steps_per_epoch}")
    logger.info(f"  Total batch size = {total_batch_size}")
    logger.info(f"  Total optimization steps = {max_train_steps}")
    logger.info(f"  Checkpointing every {checkpointing_steps} optimization steps")

    progress_bar = tqdm(range(max_train_steps), disable=not accelerator.is_local_main_process, desc="Steps")
    global_step = 0
    text_layers = tuple(args.text_encoder_out_layers)

    for epoch in range(num_train_epochs):
        transformer.train()
        for batch in dataloader:
            with accelerator.accumulate(transformer):
                source = batch["source"].to(accelerator.device, dtype=weight_dtype)
                target = batch["target"].to(accelerator.device, dtype=weight_dtype)

                with torch.no_grad():
                    prompt_embeds, text_ids = pipe.encode_prompt(
                        prompt=batch["prompt"],
                        device=accelerator.device,
                        max_sequence_length=args.max_sequence_length,
                        text_encoder_out_layers=text_layers,
                    )
                    prompt_embeds = prompt_embeds.to(accelerator.device, dtype=weight_dtype)
                    text_ids = text_ids.to(accelerator.device)

                    target_latents = encode_flux2_image_latents(pipe, target).to(dtype=weight_dtype)
                    cond_latents = encode_flux2_image_latents(pipe, source).to(dtype=weight_dtype)
                    cond_packed = pipe._pack_latents(cond_latents)
                    cond_ids = prepare_condition_ids(pipe, cond_latents, source.shape[0])

                noise = torch.randn_like(target_latents)
                batch_size = target_latents.shape[0]
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=batch_size,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * scheduler.config.num_train_timesteps).long()
                timesteps = scheduler.timesteps[indices].to(device=target_latents.device)
                sigmas = get_sigmas(
                    scheduler,
                    timesteps,
                    n_dim=target_latents.ndim,
                    dtype=target_latents.dtype,
                    device=target_latents.device,
                )
                noisy_latents = (1.0 - sigmas) * target_latents + sigmas * noise
                packed_noisy = pipe._pack_latents(noisy_latents)
                latent_ids = pipe._prepare_latent_ids(noisy_latents).to(accelerator.device)

                hidden_states = torch.cat([cond_packed, packed_noisy], dim=1).to(dtype=weight_dtype)
                img_ids = torch.cat([cond_ids, latent_ids], dim=1)

                pred = transformer(
                    hidden_states=hidden_states,
                    timestep=(timesteps / 1000).to(dtype=weight_dtype),
                    guidance=None,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=img_ids,
                    return_dict=False,
                    kv_cache_mode="extract",
                    num_ref_tokens=cond_packed.shape[1],
                    ref_fixed_timestep=0.0,
                )[0]
                target_flow = pipe._pack_latents(noise - target_latents)
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                weighting = weighting.reshape(batch_size, 1, 1).to(pred.dtype)
                squared_error = (pred.float() - target_flow.float()).pow(2)
                weighted_error = weighting * squared_error
                if args.roi_loss_lambda > 0:
                    mask = batch.get("mask")
                    if mask is None:
                        raise ValueError(
                            "--roi-loss-lambda > 0 requires masks in the batch; "
                            "set --mask-column or disable ROI loss with --roi-loss-lambda 0."
                        )
                    roi_mask = mask.to(device=pred.device, dtype=torch.float32)
                    roi_mask = F.interpolate(roi_mask, size=target_latents.shape[-2:], mode="nearest")
                    roi_weight = 1.0 + args.roi_loss_lambda * roi_mask
                    if args.roi_loss_normalize:
                        roi_weight = roi_weight / roi_weight.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                    roi_weight = roi_weight.flatten(2).transpose(1, 2).to(weighted_error.dtype)
                    weighted_error = weighted_error * roi_weight
                loss = weighted_error.reshape(batch_size, -1).mean(dim=1).mean()
                flow_loss_val = float(loss.detach().item())

                # ---- Front-2 (v2): NORMALIZED symmetric decode-aware + bg-anchor (low-sigma gated) ----
                dec_loss_val = peak_loss_val = bg_anchor_val = bright_ratio_val = tbright_ratio_val = 0.0
                stat_loss_val = stat_pre_val = stat_contra_val = stat_grad_val = 0.0
                tum_delta_ratio_val = contra_ratio_val = 0.0
                if (
                    args.decode_loss_lambda > 0
                    or args.peak_loss_lambda > 0
                    or args.bg_anchor_lambda > 0
                    or args.roi_stat_loss_lambda > 0
                ):
                    gate = (sigmas.reshape(batch_size) < args.decode_sigma_max)
                    if gate.any():
                        recs = batch["record"]
                        low = torch.tensor([float(r["pre_min"]) for r in recs], device=pred.device).view(-1, 1, 1, 1)
                        oracle_h = torch.tensor([float(r["target_q99p99"]) for r in recs], device=pred.device).view(-1, 1, 1, 1)
                        learned_h = torch.tensor([float(r.get("pec_pred_high", r["target_q99p99"])) for r in recs],
                                                 device=pred.device).view(-1, 1, 1, 1)
                        Cz = float(args.hybrid_core); s = float(args.hybrid_split); gm = float(args.decode_gamma)
                        rng = (oracle_h - low).clamp_min(1e-6)            # (1) per-sample dynamic range for normalization
                        dec_h = learned_h if args.decode_high == "learned" else oracle_h
                        # x0 estimate from flow prediction: x_t = x0 + sigma * v  ->  x0 = x_t - sigma * v
                        v_unpacked = pred.float().permute(0, 2, 1).reshape(target_latents.shape)
                        x0_pred = noisy_latents.float() - sigmas.float() * v_unpacked
                        png_pred = decode_latents_to_pngnorm(pipe, x0_pred.to(weight_dtype), weight_dtype)
                        png_gt = (target.float() * 0.5 + 0.5).clamp(0, 1).mean(dim=1, keepdim=True)
                        if args.decode_contract == "pec":
                            z_pred = pec_decode_torch(png_pred, low, dec_h, gm)
                            with torch.no_grad():
                                z_gt = pec_decode_torch(png_gt, low, oracle_h, gm)
                                png_pre = (source.float() * 0.5 + 0.5).clamp(0, 1).mean(dim=1, keepdim=True)
                                z_pre = pec_decode_torch(png_pre, low, oracle_h, gm)
                        else:
                            z_pred = hybrid_decode_torch(png_pred, low, Cz, dec_h, s, gm)
                            with torch.no_grad():
                                z_gt = hybrid_decode_torch(png_gt, low, Cz, oracle_h, s, gm)
                                png_pre = (source.float() * 0.5 + 0.5).clamp(0, 1).mean(dim=1, keepdim=True)
                                z_pre = hybrid_decode_torch(png_pre, low, Cz, oracle_h, s, gm)
                        g = gate.float().view(-1, 1, 1, 1)
                        denom = g.sum().clamp_min(1.0)
                        m512 = batch.get("mask")
                        m512 = m512.to(pred.device, torch.float32) if m512 is not None else torch.zeros_like(z_gt)
                        if m512.shape[-2:] != z_gt.shape[-2:]:
                            m512 = F.interpolate(m512, size=z_gt.shape[-2:], mode="nearest")
                        if args.roi_stat_loss_lambda > 0 and batch.get("mask") is None:
                            raise ValueError("--roi-stat-loss-lambda > 0 requires --mask-column with non-empty masks.")
                        # (2) normalized SYMMETRIC decode-aware reconstruction (z-residual / dynamic range)
                        if args.decode_loss_lambda > 0:
                            w = (1.0 + args.roi_loss_lambda * m512)
                            resid = (z_pred - z_gt) / rng
                            l1 = (w * resid.abs()).mean(dim=(1, 2, 3), keepdim=True)
                            dec_loss = (g * l1).sum() / denom
                            loss = loss + args.decode_loss_lambda * dec_loss
                            dec_loss_val = float(dec_loss.detach().item())
                        # (4) background brightness anchor — forbids global over-enhancement leakage
                        bg = 1.0 - m512
                        nbg = bg.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
                        mp = (bg * z_pred).sum(dim=(1, 2, 3), keepdim=True) / nbg
                        mg = (bg * z_gt).sum(dim=(1, 2, 3), keepdim=True) / nbg
                        if args.bg_anchor_lambda > 0:
                            anchor = ((mp - mg).abs() / rng)
                            bg_loss = (g * anchor).sum() / denom
                            loss = loss + args.bg_anchor_lambda * bg_loss
                            bg_anchor_val = float(bg_loss.detach().item())
                        # zero-cost over-enhancement detectors: pooled bright ratio over (z-low)>=0
                        # (pooled sums over gated samples -> robust vs per-sample near-zero/negative means)
                        with torch.no_grad():
                            gp = g  # (B,1,1,1)
                            zp0 = (z_pred - low); zg0 = (z_gt - low)
                            bgm = 1.0 - m512
                            bright_ratio_val = float(((gp * bgm * zp0).sum() /
                                                      (gp * bgm * zg0).sum().clamp_min(1e-6)).item())
                            tbright_ratio_val = float(((gp * m512 * zp0).sum() /
                                                       (gp * m512 * zg0).sum().clamp_min(1e-6)).item())
                        # optional (off in v2): asymmetric peak
                        if args.peak_loss_lambda > 0:
                            wi = ((z_gt - low) / rng).clamp(0, 1)
                            diff = (z_gt - z_pred) / rng
                            asym = args.peak_asym_alpha * F.relu(diff) + F.relu(-diff)
                            num = (m512 * wi * asym).sum(dim=(1, 2, 3), keepdim=True)
                            den = (m512 * wi).sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
                            peak = (g * (num / den)).sum() / denom
                            loss = loss + args.peak_loss_lambda * peak
                            peak_loss_val = float(peak.detach().item())

                        # ROI-stat: low-weight case-matched tumor enhancement/conspicuity matching.
                        if args.roi_stat_loss_lambda > 0:
                            g1 = gate.float()
                            tumor_mean_pred, tumor_valid = masked_mean(z_pred, m512)
                            tumor_mean_gt, _ = masked_mean(z_gt, m512)
                            tumor_mean_pre, _ = masked_mean(z_pre, m512)
                            delta_pred = tumor_mean_pred - tumor_mean_pre
                            delta_gt = tumor_mean_gt - tumor_mean_pre
                            pre_valid = tumor_valid * (delta_gt.abs() > args.roi_stat_delta_min).float() * g1
                            pre_norm = (delta_pred - delta_gt) / delta_gt.abs().clamp_min(args.roi_stat_delta_min)
                            pre_each = F.smooth_l1_loss(pre_norm, torch.zeros_like(pre_norm), reduction="none")
                            pre_loss = (pre_each * pre_valid).sum() / pre_valid.sum().clamp_min(1.0)
                            stat_total = args.roi_stat_pre_delta_weight * pre_loss
                            stat_pre_val = float(pre_loss.detach().item())
                            with torch.no_grad():
                                delta_den = delta_gt.sign().masked_fill(delta_gt == 0, 1.0) * delta_gt.abs().clamp_min(args.roi_stat_delta_min)
                                tum_ratio = delta_pred / delta_den
                                tum_delta_ratio_val = float((tum_ratio * pre_valid).sum().div(pre_valid.sum().clamp_min(1.0)).item())

                            contra_loss = z_pred.new_tensor(0.0)
                            c512 = batch.get("contra_mask")
                            if c512 is not None and args.roi_stat_contra_weight > 0:
                                c512 = c512.to(pred.device, torch.float32)
                                if c512.shape[-2:] != z_gt.shape[-2:]:
                                    c512 = F.interpolate(c512, size=z_gt.shape[-2:], mode="nearest")
                                contra_mean_pred, contra_valid = masked_mean(z_pred, c512)
                                contra_mean_gt, _ = masked_mean(z_gt, c512)
                                consp_pred = tumor_mean_pred - contra_mean_pred
                                consp_gt = tumor_mean_gt - contra_mean_gt
                                c_valid = tumor_valid * contra_valid * (consp_gt.abs() > args.roi_stat_delta_min).float() * g1
                                c_norm = (consp_pred - consp_gt) / consp_gt.abs().clamp_min(args.roi_stat_delta_min)
                                c_each = F.smooth_l1_loss(c_norm, torch.zeros_like(c_norm), reduction="none")
                                contra_loss = (c_each * c_valid).sum() / c_valid.sum().clamp_min(1.0)
                                stat_total = stat_total + args.roi_stat_contra_weight * contra_loss
                                stat_contra_val = float(contra_loss.detach().item())
                                with torch.no_grad():
                                    consp_den = consp_gt.sign().masked_fill(consp_gt == 0, 1.0) * consp_gt.abs().clamp_min(args.roi_stat_delta_min)
                                    cr = consp_pred / consp_den
                                    contra_ratio_val = float((cr * c_valid).sum().div(c_valid.sum().clamp_min(1.0)).item())

                            grad_loss = z_pred.new_tensor(0.0)
                            if args.roi_stat_grad_weight > 0:
                                grad_pred, grad_valid = tumor_gradient_energy(z_pred, m512)
                                with torch.no_grad():
                                    grad_gt, _ = tumor_gradient_energy(z_gt, m512)
                                grad_valid = grad_valid * g1
                                grad_norm = torch.log((grad_pred + 1e-6) / (grad_gt + 1e-6))
                                grad_each = F.smooth_l1_loss(grad_norm, torch.zeros_like(grad_norm), reduction="none")
                                grad_loss = (grad_each * grad_valid).sum() / grad_valid.sum().clamp_min(1.0)
                                stat_total = stat_total + args.roi_stat_grad_weight * grad_loss
                                stat_grad_val = float(grad_loss.detach().item())

                            loss = loss + args.roi_stat_loss_lambda * stat_total
                            stat_loss_val = float(stat_total.detach().item())

                accelerator.backward(loss)
                audit_optimizer_step = global_step + 1
                if gradient_audit is not None and accelerator.sync_gradients:
                    gradient_audit.observe_before_optimizer_step(audit_optimizer_step)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_([p for p in transformer.parameters() if p.requires_grad], args.max_grad_norm)
                optimizer.step()
                if gradient_audit is not None and accelerator.sync_gradients:
                    gradient_audit.observe_after_optimizer_step(audit_optimizer_step)
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                global_step += 1
                progress_bar.update(1)
                current_epoch = min((global_step / steps_per_epoch), epoch_target)
                logs = {
                    "loss": float(loss.detach().item()),
                    "flow": flow_loss_val,
                    "decode": dec_loss_val,
                    "bganch": bg_anchor_val,
                    "peak": peak_loss_val,
                    "bright": bright_ratio_val,
                    "tbright": tbright_ratio_val,
                    "stat": stat_loss_val,
                    "stat_pre": stat_pre_val,
                    "stat_contra": stat_contra_val,
                    "stat_grad": stat_grad_val,
                    "tumratio": tum_delta_ratio_val,
                    "contraratio": contra_ratio_val,
                    "lr": lr_scheduler.get_last_lr()[0],
                    "epoch": current_epoch,
                }
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

                if (
                    accelerator.is_main_process
                    and global_step >= args.checkpointing_start_steps
                    and global_step % checkpointing_steps == 0
                ):
                    save_dir = args.output_dir / f"checkpoint-{global_step}"
                    save_easycontrol_processors(accelerator.unwrap_model(transformer), save_dir)
                    write_training_state(
                        save_dir,
                        global_step=global_step,
                        current_epoch=current_epoch,
                        max_train_steps=max_train_steps,
                        steps_per_epoch=steps_per_epoch,
                        checkpointing_steps=checkpointing_steps,
                        args=args,
                    )
                    logger.info(f"Saved formal EasyControl checkpoint to {save_dir}")

            if global_step >= max_train_steps:
                break
        if global_step >= max_train_steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = args.output_dir / "checkpoint-final"
        save_easycontrol_processors(accelerator.unwrap_model(transformer), final_dir)
        write_training_state(
            final_dir,
            global_step=global_step,
            current_epoch=min((global_step / steps_per_epoch), epoch_target),
            max_train_steps=max_train_steps,
            steps_per_epoch=steps_per_epoch,
            checkpointing_steps=checkpointing_steps,
            args=args,
        )
        logger.info(f"Saved final formal EasyControl checkpoint to {final_dir}")
    accelerator.end_training()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

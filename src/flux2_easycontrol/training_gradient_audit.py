from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class _ParameterObservation:
    shape: list[int]
    dtype: str
    grad_none_steps: int = 0
    grad_nonfinite_steps: int = 0
    grad_nonzero_steps: int = 0
    grad_norms: list[float] = field(default_factory=list)


class TrainingGradientAudit:
    """Audit real gradients inside the trainer, before clipping and optimizer zeroing.

    The initialized snapshot is taken *after* ``accelerator.prepare``, so it is the exact state
    used by the distributed optimizer rather than a separately reconstructed random LoRA.
    """

    def __init__(
        self,
        *,
        model: torch.nn.Module,
        audit_steps: int,
        output_path: Path,
        is_main_process: bool,
        seed: int | None,
        frozen_components: dict[str, torch.nn.Module],
    ) -> None:
        if audit_steps < 3:
            raise ValueError(
                "gradient audit requires at least 3 optimizer steps: warmup may make step 1 LR zero, "
                "then zero-up LoRA down projections receive signal only after the up projection moves"
            )
        self.model = model
        self.audit_steps = audit_steps
        self.output_path = output_path
        self.is_main_process = is_main_process
        self.seed = seed
        self.frozen_components = frozen_components
        self.trainable = {
            name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        if not self.trainable:
            raise ValueError("gradient audit found no trainable parameters")
        self.initial = {
            name: parameter.detach().float().cpu().clone()
            for name, parameter in self.trainable.items()
        }
        self.observations = {
            name: _ParameterObservation(list(parameter.shape), str(parameter.dtype))
            for name, parameter in self.trainable.items()
        }
        self.frozen_grad_violations: list[dict] = []
        self.observed_steps = 0
        self.completed = False

    def observe_before_optimizer_step(self, optimizer_step: int) -> None:
        if self.completed or optimizer_step > self.audit_steps:
            return
        self.observed_steps += 1
        for name, parameter in self.trainable.items():
            observation = self.observations[name]
            gradient = parameter.grad
            if gradient is None:
                observation.grad_none_steps += 1
                continue
            finite = bool(torch.isfinite(gradient).all())
            if not finite:
                observation.grad_nonfinite_steps += 1
            norm = float(gradient.detach().float().norm().item())
            observation.grad_norms.append(norm)
            if norm > 0:
                observation.grad_nonzero_steps += 1

        for component_name, component in self.frozen_components.items():
            for name, parameter in component.named_parameters():
                if parameter.requires_grad:
                    continue
                if parameter.grad is not None:
                    norm = float(parameter.grad.detach().float().norm().item())
                    self.frozen_grad_violations.append(
                        {
                            "optimizer_step": optimizer_step,
                            "component": component_name,
                            "parameter": name,
                            "grad_norm": norm,
                        }
                    )

    def observe_after_optimizer_step(self, optimizer_step: int) -> dict | None:
        if self.completed or optimizer_step < self.audit_steps:
            return None
        if self.observed_steps != self.audit_steps:
            raise RuntimeError(
                f"gradient audit expected {self.audit_steps} observations, got {self.observed_steps}"
            )
        per_parameter = []
        for name, parameter in self.trainable.items():
            observation = self.observations[name]
            final = parameter.detach().float().cpu()
            update_norm = float((final - self.initial[name]).norm().item())
            per_parameter.append(
                {
                    "name": name,
                    "shape": observation.shape,
                    "dtype": observation.dtype,
                    "grad_none_steps": observation.grad_none_steps,
                    "grad_nonfinite_steps": observation.grad_nonfinite_steps,
                    "grad_nonzero_steps": observation.grad_nonzero_steps,
                    "grad_norms_before_clip": observation.grad_norms,
                    "max_grad_norm_before_clip": max(observation.grad_norms, default=0.0),
                    "update_l2_after_audit_steps": update_norm,
                }
            )

        never_nonzero = [row["name"] for row in per_parameter if row["grad_nonzero_steps"] == 0]
        nonfinite = [row["name"] for row in per_parameter if row["grad_nonfinite_steps"] > 0]
        result = {
            "status": "pass" if not never_nonzero and not nonfinite and not self.frozen_grad_violations else "fail",
            "evidence_scope": "real trainer gradients observed after backward and before clipping/optimizer step",
            "seed": self.seed,
            "audit_optimizer_steps": self.audit_steps,
            "trainable_parameter_tensors": len(per_parameter),
            "trainable_parameters": sum(parameter.numel() for parameter in self.trainable.values()),
            "tensors_with_nonzero_gradient": len(per_parameter) - len(never_nonzero),
            "tensors_never_nonzero": never_nonzero,
            "tensors_with_nonfinite_gradient": nonfinite,
            "frozen_gradient_violations": self.frozen_grad_violations,
            "initial_snapshot_timing": "after accelerator.prepare, before first forward",
            "movement_is_not_used_as_gradient_proof": True,
            "per_parameter": per_parameter,
        }
        if self.is_main_process:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self.output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        self.completed = True
        if result["status"] != "pass":
            raise RuntimeError(
                "gradient audit failed: "
                f"never_nonzero={never_nonzero[:5]} nonfinite={nonfinite[:5]} "
                f"frozen_grad_violations={len(self.frozen_grad_violations)}"
            )
        return result

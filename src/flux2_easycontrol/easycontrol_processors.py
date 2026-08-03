from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_flux2 import (
    Flux2KVCache,
    Flux2KVLayerCache,
    _flux2_kv_causal_attention,
    _get_qkv_projections,
)
from diffusers.models.attention_dispatch import dispatch_attention_fn


class EasyControlLoRALinear(nn.Module):
    """LoRA layer whose update is active only on condition/reference tokens."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        network_alpha: float | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.down = nn.Linear(in_features, rank, bias=False, device=device, dtype=dtype)
        self.up = nn.Linear(rank, out_features, bias=False, device=device, dtype=dtype)
        self.rank = rank
        self.network_alpha = network_alpha
        nn.init.normal_(self.down.weight, std=1.0 / rank)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden_states: torch.Tensor, *, cond_start: int, cond_tokens: int) -> torch.Tensor:
        if cond_tokens <= 0:
            return torch.zeros(
                *hidden_states.shape[:-1],
                self.up.out_features,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        masked = torch.zeros_like(hidden_states)
        masked[:, cond_start : cond_start + cond_tokens, :] = hidden_states[
            :, cond_start : cond_start + cond_tokens, :
        ]
        out = self.up(self.down(masked.to(self.down.weight.dtype)))
        if self.network_alpha is not None:
            out = out * (self.network_alpha / self.rank)
        return out.to(hidden_states.dtype)


class EasyControlFlux2KVAttnProcessor(nn.Module):
    """FLUX.2 double-stream KV processor with condition-token-only LoRA.

    Sequence layout follows FLUX.2 Klein KV: image stream is `[ref, img]` in
    extract mode, and `[img]` in cached mode. Text tokens are concatenated
    inside attention as `[txt, ref, img]`.
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(self, dim: int, rank: int = 128, network_alpha: float | None = 128) -> None:
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(f"{self.__class__.__name__} requires PyTorch 2.0.")
        self.q_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)
        self.k_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)
        self.v_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)
        self.out_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor = None,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        kv_cache: Flux2KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        num_ref_tokens: int = 0,
    ) -> torch.Tensor:
        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )

        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            query = query + self.q_lora(hidden_states, cond_start=0, cond_tokens=num_ref_tokens)
            key = key + self.k_lora(hidden_states, cond_start=0, cond_tokens=num_ref_tokens)
            value = value + self.v_lora(hidden_states, cond_start=0, cond_tokens=num_ref_tokens)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))

            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        num_txt_tokens = encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0

        if kv_cache_mode == "extract" and kv_cache is not None and num_ref_tokens > 0:
            ref_start = num_txt_tokens
            ref_end = num_txt_tokens + num_ref_tokens
            kv_cache.store(key[:, ref_start:ref_end].clone(), value[:, ref_start:ref_end].clone())

        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            hidden_states = _flux2_kv_causal_attention(
                query, key, value, num_txt_tokens, num_ref_tokens, backend=self._attention_backend
            )
        elif kv_cache_mode == "cached" and kv_cache is not None:
            hidden_states = _flux2_kv_causal_attention(
                query, key, value, num_txt_tokens, 0, kv_cache=kv_cache, backend=self._attention_backend
            )
        else:
            hidden_states = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )

        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            hidden_states = hidden_states + self.out_lora(hidden_states, cond_start=0, cond_tokens=num_ref_tokens)
        hidden_states = attn.to_out[1](hidden_states)

        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class EasyControlFlux2KVParallelSelfAttnProcessor(nn.Module):
    """FLUX.2 single-stream KV processor with condition-token-only QKV LoRA.

    ``enable_q_lora=False`` is used for the final single-stream block.  Reference-token query
    outputs from that block are discarded immediately after the block, so that Q adapter has no
    path to the generated image or cached reference K/V and is structurally untrainable.
    """

    _attention_backend = None
    _parallel_config = None

    def __init__(
        self,
        dim: int,
        rank: int = 128,
        network_alpha: float | None = 128,
        *,
        enable_q_lora: bool = True,
    ) -> None:
        super().__init__()
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError(f"{self.__class__.__name__} requires PyTorch 2.0.")
        self.q_lora = (
            EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)
            if enable_q_lora
            else None
        )
        self.k_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)
        self.v_lora = EasyControlLoRALinear(dim, dim, rank, network_alpha=network_alpha)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        image_rotary_emb: torch.Tensor | None = None,
        kv_cache: Flux2KVLayerCache | None = None,
        kv_cache_mode: str | None = None,
        num_txt_tokens: int = 0,
        num_ref_tokens: int = 0,
    ) -> torch.Tensor:
        hidden_states_proj = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states_proj, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1
        )
        query, key, value = qkv.chunk(3, dim=-1)

        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            ref_start = num_txt_tokens
            if self.q_lora is not None:
                query = query + self.q_lora(
                    hidden_states, cond_start=ref_start, cond_tokens=num_ref_tokens
                )
            key = key + self.k_lora(hidden_states, cond_start=ref_start, cond_tokens=num_ref_tokens)
            value = value + self.v_lora(hidden_states, cond_start=ref_start, cond_tokens=num_ref_tokens)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        if kv_cache_mode == "extract" and kv_cache is not None and num_ref_tokens > 0:
            ref_start = num_txt_tokens
            ref_end = num_txt_tokens + num_ref_tokens
            kv_cache.store(key[:, ref_start:ref_end].clone(), value[:, ref_start:ref_end].clone())

        if kv_cache_mode == "extract" and num_ref_tokens > 0:
            attn_output = _flux2_kv_causal_attention(
                query, key, value, num_txt_tokens, num_ref_tokens, backend=self._attention_backend
            )
        elif kv_cache_mode == "cached" and kv_cache is not None:
            attn_output = _flux2_kv_causal_attention(
                query, key, value, num_txt_tokens, 0, kv_cache=kv_cache, backend=self._attention_backend
            )
        else:
            attn_output = dispatch_attention_fn(
                query,
                key,
                value,
                attn_mask=attention_mask,
                backend=self._attention_backend,
                parallel_config=self._parallel_config,
            )

        attn_output = attn_output.flatten(2, 3).to(query.dtype)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([attn_output, mlp_hidden_states], dim=-1)
        return attn.to_out(hidden_states)


def install_easycontrol_processors(
    transformer: torch.nn.Module,
    *,
    rank: int = 128,
    network_alpha: float | None = 128,
) -> int:
    """Install formal EasyControl processors and return trainable parameter count."""

    dim = int(transformer.config.num_attention_heads * transformer.config.attention_head_dim)
    for block in transformer.transformer_blocks:
        block.attn.set_processor(EasyControlFlux2KVAttnProcessor(dim=dim, rank=rank, network_alpha=network_alpha))
    single_blocks = list(transformer.single_transformer_blocks)
    for index, block in enumerate(single_blocks):
        block.attn.set_processor(
            EasyControlFlux2KVParallelSelfAttnProcessor(
                dim=dim,
                rank=rank,
                network_alpha=network_alpha,
                enable_q_lora=index < len(single_blocks) - 1,
            )
        )

    trainable = 0
    for name, parameter in transformer.named_parameters():
        requires_grad = ".processor." in name
        parameter.requires_grad_(requires_grad)
        if requires_grad:
            trainable += parameter.numel()
    return trainable


def easycontrol_state_dict(transformer: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in transformer.state_dict().items() if ".processor." in name}


def save_easycontrol_processors(
    transformer: torch.nn.Module,
    save_dir: str | Path,
    *,
    weight_name: str = "easycontrol_lora.safetensors",
) -> None:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_file(easycontrol_state_dict(transformer), str(save_dir / weight_name))


def load_easycontrol_processors(
    transformer: torch.nn.Module,
    path: str | Path,
    *,
    rank: int = 128,
    network_alpha: float | None = 128,
) -> tuple[list[str], list[str]]:
    install_easycontrol_processors(transformer, rank=rank, network_alpha=network_alpha)
    tensors = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        for key in handle.keys():
            tensors[key] = handle.get_tensor(key)
    missing, unexpected = transformer.load_state_dict(tensors, strict=False)
    relevant_missing = [key for key in missing if ".processor." in key]
    # Backward compatibility: historical checkpoints contain the two tensors from the final
    # single-block Q LoRA.  They never affected an output, so ignoring only those keys is exact.
    final_single_index = len(transformer.single_transformer_blocks) - 1
    dead_prefix = f"single_transformer_blocks.{final_single_index}.attn.processor.q_lora."
    relevant_unexpected = [key for key in unexpected if not key.startswith(dead_prefix)]
    return relevant_missing, relevant_unexpected

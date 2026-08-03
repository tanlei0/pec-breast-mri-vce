from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.parameter import Parameter

from .tokenization import STAT_TYPE_TO_ID, build_token_specs


class ReGLU(nn.Module):
    """ReGLU activation used by the FT-Transformer feed-forward block."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] % 2:
            raise ValueError(f"ReGLU expects an even hidden dimension, got {x.shape[-1]}")
        a, b = x.chunk(2, dim=-1)
        return a * F.relu(b)


class FTNumericalFeatureTokenizer(nn.Module):
    """FT-Transformer-style numerical tokenizer: T_j = x_j * W_j + b_j."""

    def __init__(self, n_tokens: int, d_model: int, *, bias: bool = True) -> None:
        super().__init__()
        if n_tokens <= 0:
            raise ValueError(f"n_tokens must be positive, got {n_tokens}")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.weight = Parameter(torch.empty(n_tokens, d_model))
        self.bias = Parameter(torch.empty(n_tokens, d_model)) if bias else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = self.weight.shape[1] ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2:
            raise ValueError(f"values must be [B, N], got {tuple(values.shape)}")
        if values.shape[1] != self.weight.shape[0]:
            raise ValueError(f"expected {self.weight.shape[0]} tokens, got {values.shape[1]}")
        x = values.unsqueeze(-1) * self.weight.unsqueeze(0)
        if self.bias is not None:
            x = x + self.bias.unsqueeze(0)
        return x


class CLSToken(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weight = Parameter(torch.empty(d_model))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = self.weight.shape[-1] ** -0.5
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, batch_size: int) -> torch.Tensor:
        return self.weight.view(1, 1, -1).expand(batch_size, 1, -1)


class FTTransformerBlock(nn.Module):
    """FT-Transformer-style PreNorm block using official PyTorch MultiheadAttention."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        attention_dropout: float,
        ffn_d_hidden: int,
        ffn_activation: str,
        ffn_dropout: float,
        residual_dropout: float,
        skip_attention_norm: bool,
    ) -> None:
        super().__init__()
        self.attention_norm = None if skip_attention_norm else nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attention_residual_dropout = nn.Dropout(residual_dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        if ffn_activation.lower() == "reglu":
            first_out = ffn_d_hidden * 2
            activation: nn.Module = ReGLU()
        elif ffn_activation.lower() == "relu":
            first_out = ffn_d_hidden
            activation = nn.ReLU()
        elif ffn_activation.lower() == "gelu":
            first_out = ffn_d_hidden
            activation = nn.GELU()
        else:
            raise ValueError(f"unsupported ffn_activation: {ffn_activation}")
        self.ffn = nn.Sequential(
            nn.Linear(d_model, first_out),
            activation,
            nn.Dropout(ffn_dropout),
            nn.Linear(ffn_d_hidden, d_model),
        )
        self.ffn_residual_dropout = nn.Dropout(residual_dropout)

    def forward(self, x: torch.Tensor, *, query_cls_only: bool = False) -> torch.Tensor:
        identity = x[:, :1] if query_cls_only else x
        attn_input_kv = x if self.attention_norm is None else self.attention_norm(x)
        attn_input_q = attn_input_kv[:, :1] if query_cls_only else attn_input_kv
        x_attn, _ = self.attention(attn_input_q, attn_input_kv, attn_input_kv, need_weights=False)
        x = identity + self.attention_residual_dropout(x_attn)
        identity = x
        x = self.ffn_norm(x)
        x = self.ffn(x)
        x = identity + self.ffn_residual_dropout(x)
        return x


class FTTransformerBackbone(nn.Module):
    """Compact local adaptation of the official FT-Transformer backbone."""

    def __init__(
        self,
        *,
        d_model: int,
        n_blocks: int,
        attention_n_heads: int,
        attention_dropout: float,
        ffn_d_hidden: int,
        ffn_activation: str,
        ffn_dropout: float,
        residual_dropout: float,
        num_outputs: int,
    ) -> None:
        super().__init__()
        if n_blocks <= 0:
            raise ValueError(f"n_blocks must be positive, got {n_blocks}")
        self.blocks = nn.ModuleList(
            [
                FTTransformerBlock(
                    d_model=d_model,
                    n_heads=attention_n_heads,
                    attention_dropout=attention_dropout,
                    ffn_d_hidden=ffn_d_hidden,
                    ffn_activation=ffn_activation,
                    ffn_dropout=ffn_dropout,
                    residual_dropout=residual_dropout,
                    skip_attention_norm=layer_idx == 0,
                )
                for layer_idx in range(n_blocks)
            ]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_outputs),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be [B, N, D], got {tuple(tokens.shape)}")
        x = tokens
        n_blocks = len(self.blocks)
        for idx, block in enumerate(self.blocks):
            x = block(x, query_cls_only=idx + 1 == n_blocks)
        return self.output(x[:, 0])


class IntensityDistributionTransformerV1(nn.Module):
    """Intensity-token FT-Transformer for PEC near-endpoint prediction.

    The model follows the FT-Transformer pattern:
    numerical feature tokenizer, [CLS] token, PreNorm Transformer blocks,
    and prediction from the final [CLS] representation. The numerical
    tokenizer is extended with statistic-type and tail-level embeddings.
    """

    def __init__(
        self,
        *,
        n_tokens: int,
        num_outputs: int,
        d_model: int = 128,
        n_blocks: int = 4,
        attention_n_heads: int = 8,
        attention_dropout: float = 0.1,
        ffn_d_hidden: int = 256,
        ffn_activation: str = "reglu",
        ffn_dropout: float = 0.1,
        residual_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.value_tokenizer = FTNumericalFeatureTokenizer(n_tokens, d_model)
        self.stat_type_embedding = nn.Embedding(len(STAT_TYPE_TO_ID), d_model)
        self.level_embedding = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = CLSToken(d_model)
        self.backbone = FTTransformerBackbone(
            d_model=d_model,
            n_blocks=n_blocks,
            attention_n_heads=attention_n_heads,
            attention_dropout=attention_dropout,
            ffn_d_hidden=ffn_d_hidden,
            ffn_activation=ffn_activation,
            ffn_dropout=ffn_dropout,
            residual_dropout=residual_dropout,
            num_outputs=num_outputs,
        )

    def forward(
        self,
        stat_type_ids: torch.Tensor,
        levels: torch.Tensor,
        values: torch.Tensor,
        *,
        extra_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = (
            self.value_tokenizer(values.float())
            + self.stat_type_embedding(stat_type_ids.long())
            + self.level_embedding(levels.unsqueeze(-1).float())
        )
        batch_size = x.shape[0]
        cls = self.cls_token(batch_size)
        chunks = [cls]
        if extra_tokens is not None:
            if extra_tokens.ndim != 3 or extra_tokens.shape[-1] != self.d_model:
                raise ValueError(
                    f"extra_tokens must be [B, K, {self.d_model}], got {tuple(extra_tokens.shape)}"
                )
            chunks.append(extra_tokens)
        chunks.append(x)
        tokens = torch.cat(chunks, dim=1)
        return self.backbone(tokens)


def build_model(config: dict[str, Any]) -> IntensityDistributionTransformerV1:
    model_cfg = config["model"]
    n_tokens = len(build_token_specs(config))
    return IntensityDistributionTransformerV1(
        n_tokens=n_tokens,
        num_outputs=len(config["target"]["names"]),
        d_model=int(model_cfg["d_model"]),
        n_blocks=int(model_cfg["n_blocks"]),
        attention_n_heads=int(model_cfg["attention_n_heads"]),
        attention_dropout=float(model_cfg["attention_dropout"]),
        ffn_d_hidden=int(model_cfg["ffn_d_hidden"]),
        ffn_activation=str(model_cfg.get("ffn_activation", "reglu")),
        ffn_dropout=float(model_cfg["ffn_dropout"]),
        residual_dropout=float(model_cfg.get("residual_dropout", 0.0)),
    )

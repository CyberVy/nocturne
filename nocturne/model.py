"""Minimal, transparent Decoder-only Piano Transformer in pure PyTorch.

Architecture (nanoGPT-style Pre-Norm GPT):
  - Learned token embeddings + learned absolute positional embeddings
  - N Pre-Norm Transformer blocks:
      LayerNorm -> Multi-Head Causal Self-Attention (PyTorch SDPA) -> Residual
      LayerNorm -> GELU Feed-Forward Network -> Residual
  - Final LayerNorm -> Linear LM head tied to token embedding weights
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from nocturne.tokenizer import PAD_TOKEN_ID, PianoTokenizer

DEFAULT_VOCAB_SIZE = PianoTokenizer().vocab_size

# Named presets targeting the 10M-30M parameter range (with default vocab_size=313, max_seq_len=1024):
#   - small:  ~11.1M params (6L / 6H / 384D)
#   - base:   ~19.6M params (6L / 8H / 512D)
#   - medium: ~29.0M params (9L / 8H / 512D)
MODEL_PRESETS: dict[str, dict[str, Any]] = {
    "small": {
        "d_model": 384,
        "n_heads": 6,
        "n_layers": 6,
        "d_ff": 1536,
        "max_seq_len": 1024,
        "dropout": 0.1,
        "bias": False,
    },
    "base": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 6,
        "d_ff": 2048,
        "max_seq_len": 1024,
        "dropout": 0.1,
        "bias": False,
    },
    "medium": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 9,
        "d_ff": 2048,
        "max_seq_len": 1024,
        "dropout": 0.1,
        "bias": False,
    },
}


@dataclass(frozen=True)
class ModelConfig:
    """Serializable configuration for PianoTransformer."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    max_seq_len: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    bias: bool = False
    pad_token_id: int = PAD_TOKEN_ID

    def __post_init__(self) -> None:
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {self.vocab_size}")
        if self.max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {self.max_seq_len}")
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}")
        if self.d_ff < 1:
            raise ValueError(f"d_ff must be >= 1, got {self.d_ff}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if not (0 <= self.pad_token_id < self.vocab_size):
            raise ValueError(
                f"pad_token_id ({self.pad_token_id}) must be in [0, {self.vocab_size})"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelConfig:
        return cls(**payload)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ModelConfig:
        if name not in MODEL_PRESETS:
            available = ", ".join(sorted(MODEL_PRESETS))
            raise ValueError(f"Unknown model preset '{name}'; available presets: {available}")
        params = {**MODEL_PRESETS[name], **overrides}
        return cls(**params)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape

        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.resid_dropout(self.out_proj(attn_out))


class FeedForward(nn.Module):
    """Position-wise GELU feed-forward network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.fc_in = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.activation = nn.GELU()
        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(self.activation(self.fc_in(x))))


class TransformerBlock(nn.Module):
    """Pre-Norm decoder-only Transformer block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.d_model, bias=config.bias)
        self.mlp = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class PianoTransformer(nn.Module):
    """Decoder-only autoregressive Transformer for solo piano MIDI token sequences."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.embed_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model, bias=config.bias)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Tie token embedding and output projection weights (counted once in parameters()).
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # GPT-2 residual projection scaling for stable Pre-Norm training across depth.
        residual_std = 0.02 / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.fc_out.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run autoregressive forward pass.

        Args:
            input_ids: Long tensor of token IDs with shape ``(batch_size, seq_len)``.
            targets: Optional shifted target token IDs with shape ``(batch_size, seq_len)``.

        Returns:
            Tuple ``(logits, loss)`` where ``logits`` has shape
            ``(batch_size, seq_len, vocab_size)`` and ``loss`` is scalar cross-entropy
            ignoring ``config.pad_token_id`` (or ``None`` if ``targets`` is omitted).
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (batch, seq_len), got shape {input_ids.shape}")
        _, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("input_ids sequence length must be >= 1")
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model max_seq_len ({self.config.max_seq_len})"
            )

        positions = torch.arange(seq_len, device=input_ids.device)
        hidden = self.embed_dropout(
            self.token_embedding(input_ids) + self.position_embedding(positions)
        )
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.ln_final(hidden)
        logits = self.lm_head(hidden)

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    f"targets shape {targets.shape} must match input_ids shape {input_ids.shape}"
                )
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=self.config.pad_token_id,
            )

        return logits, loss

    def count_parameters(
        self,
        *,
        trainable_only: bool = True,
        exclude_position_embedding: bool = False,
    ) -> int:
        """Return unique parameter count (tied input/output embeddings counted once)."""
        total = sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)
        if exclude_position_embedding and (
            not trainable_only or self.position_embedding.weight.requires_grad
        ):
            total -= self.position_embedding.weight.numel()
        return total

    def configure_optimizers(
        self,
        weight_decay: float,
        learning_rate: float,
        betas: tuple[float, float] = (0.9, 0.95),
        device_type: str | None = None,
    ) -> torch.optim.AdamW:
        """Create AdamW with decoupled weight decay (decay 2D+ tensors, skip norms/biases)."""
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        decay_params = [p for p in trainable_params if p.ndim >= 2]
        no_decay_params = [p for p in trainable_params if p.ndim < 2]

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        if device_type is None:
            device_type = self.token_embedding.weight.device.type
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra_args = {"fused": True} if (device_type == "cuda" and fused_available) else {}

        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)

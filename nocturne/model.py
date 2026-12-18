"""Minimal, transparent Decoder-only Piano Transformer in pure PyTorch.

Supports two Pre-Norm decoder-only variants selectable via ``ModelConfig``:
  - Phase 1 baseline: learned absolute positional embeddings + LayerNorm + GELU FFN
  - Phase 1.5 modern: Rotary Position Embeddings (RoPE) + RMSNorm + SwiGLU FFN

Both variants use PyTorch ``scaled_dot_product_attention``, tied token embeddings /
LM head weights, GPT-2 residual initialization scaling, and optional incremental
KV caching for fast autoregressive decoding.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F
from torch import nn

from nocturne.tokenizer import PAD_TOKEN_ID, PianoTokenizer

DEFAULT_VOCAB_SIZE = PianoTokenizer().vocab_size

# Each layer caches (k, v) tensors of shape (batch_size, n_heads, cache_len, head_dim).
LayerKVCache = tuple[torch.Tensor, torch.Tensor]
KVCache = list[LayerKVCache]

VALID_POS_ENCODINGS = ("learned", "rope")
VALID_NORM_TYPES = ("layernorm", "rmsnorm")
VALID_MLP_TYPES = ("gelu", "swiglu")

# Named presets targeting the 10M-30M parameter range (with default vocab_size=313):
#   Phase 1 (learned + LayerNorm + GELU, ctx=1024):
#     - small:         ~11.1M params (6L / 6H / 384D)
#     - base:          ~19.6M params (6L / 8H / 512D)
#     - medium:        ~29.0M params (9L / 8H / 512D)
#   Phase 1.5 modern (RoPE + RMSNorm + SwiGLU, ctx=2048):
#     - modern_base:   ~19.4M params (6L / 8H / 512D / 1408FF)
#     - modern_medium: ~29.1M params (9L / 8H / 512D / 1408FF)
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
    "modern_base": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 6,
        "d_ff": 1408,
        "max_seq_len": 2048,
        "dropout": 0.1,
        "bias": False,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "mlp_type": "swiglu",
    },
    "modern_medium": {
        "d_model": 512,
        "n_heads": 8,
        "n_layers": 9,
        "d_ff": 1408,
        "max_seq_len": 2048,
        "dropout": 0.1,
        "bias": False,
        "pos_encoding": "rope",
        "norm_type": "rmsnorm",
        "mlp_type": "swiglu",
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
    pos_encoding: str = "learned"
    norm_type: str = "layernorm"
    mlp_type: str = "gelu"
    rope_theta: float = 10000.0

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
        if self.pos_encoding not in VALID_POS_ENCODINGS:
            raise ValueError(
                f"pos_encoding must be one of {VALID_POS_ENCODINGS}, got '{self.pos_encoding}'"
            )
        if self.norm_type not in VALID_NORM_TYPES:
            raise ValueError(
                f"norm_type must be one of {VALID_NORM_TYPES}, got '{self.norm_type}'"
            )
        if self.mlp_type not in VALID_MLP_TYPES:
            raise ValueError(f"mlp_type must be one of {VALID_MLP_TYPES}, got '{self.mlp_type}'")
        if self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0.0, got {self.rope_theta}")
        if self.pos_encoding == "rope" and self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires an even head_dim (d_model // n_heads), got {self.head_dim}"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelConfig:
        # Missing Phase 1.5 keys fall back to Phase 1 defaults for checkpoint compatibility.
        return cls(**payload)

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> ModelConfig:
        if name not in MODEL_PRESETS:
            available = ", ".join(sorted(MODEL_PRESETS))
            raise ValueError(f"Unknown model preset '{name}'; available presets: {available}")
        params = {**MODEL_PRESETS[name], **overrides}
        return cls(**params)


def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for Rotary Position Embeddings (RoPE).

    Returns ``(cos, sin)`` each of shape ``(max_seq_len, head_dim // 2)`` in float32.
    """
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {head_dim}")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply rotary position embeddings to query or key tensor ``(B, H, T, D)``.

    Rotates adjacent pairs ``(x[..., 0::2], x[..., 1::2])`` in float32 and casts
    back to ``x.dtype`` so fp16 training/inference preserves rotation accuracy.
    """
    cos_b = cos.float().unsqueeze(0).unsqueeze(0)
    sin_b = sin.float().unsqueeze(0).unsqueeze(0)

    x_fp32 = x.float()
    x_even = x_fp32[..., 0::2]
    x_odd = x_fp32[..., 1::2]

    rot_even = x_even * cos_b - x_odd * sin_b
    rot_odd = x_even * sin_b + x_odd * cos_b

    out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    return out.to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (computed in float32 for fp16 stability)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        x_norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x_norm.to(dtype=x.dtype) * self.weight


def _build_norm(config: ModelConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model)
    return nn.LayerNorm(config.d_model, bias=config.bias)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE and incremental KV Cache."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.dropout = config.dropout

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerKVCache | None]:
        batch_size, seq_len, d_model = x.shape

        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        # Rotate Q and K at their absolute positions before appending to past KV cache.
        if rope_cos is not None and rope_sin is not None:
            q = apply_rotary_emb(q, rope_cos, rope_sin)
            k = apply_rotary_emb(k, rope_cos, rope_sin)

        past_len = 0
        if kv_cache is not None:
            past_k, past_v = kv_cache
            past_len = past_k.size(2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        present_kv: LayerKVCache | None = (k, v) if use_cache else None

        attn_mask: torch.Tensor | None = None
        if past_len == 0:
            is_causal = True
        elif seq_len == 1:
            # Single incremental token attends to every cached key plus itself.
            is_causal = False
        else:
            # Chunked prefill with cache: query i (pos past_len + i) attends to keys <= past_len + i
            total_len = past_len + seq_len
            query_pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            key_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            attn_mask = key_pos <= query_pos
            is_causal = False

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, d_model)
        return self.resid_dropout(self.out_proj(attn_out)), present_kv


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


class SwiGLUFeedForward(nn.Module):
    """Position-wise SwiGLU feed-forward network: SiLU(gate(x)) * up(x) -> out."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=config.bias)
        self.fc_out = nn.Linear(config.d_ff, config.d_model, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc_out(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm decoder-only Transformer block."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.ln_1 = _build_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = _build_norm(config)
        self.mlp: FeedForward | SwiGLUFeedForward = (
            SwiGLUFeedForward(config) if config.mlp_type == "swiglu" else FeedForward(config)
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, LayerKVCache | None]:
        attn_out, present_kv = self.attn(
            self.ln_1(x),
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv


class PianoTransformer(nn.Module):
    """Decoder-only autoregressive Transformer for solo piano MIDI token sequences."""

    rope_cos: torch.Tensor | None
    rope_sin: torch.Tensor | None

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "learned":
            self.position_embedding: nn.Embedding | None = nn.Embedding(
                config.max_seq_len, config.d_model
            )
            self.register_buffer("rope_cos", None, persistent=False)
            self.register_buffer("rope_sin", None, persistent=False)
        else:
            self.position_embedding = None
            rope_cos, rope_sin = precompute_rope_freqs(
                config.head_dim, config.max_seq_len, config.rope_theta
            )
            self.register_buffer("rope_cos", rope_cos, persistent=False)
            self.register_buffer("rope_sin", rope_sin, persistent=False)

        self.embed_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.ln_final = _build_norm(config)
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

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kv_cache: KVCache | None = None,
        use_cache: Literal[False] = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    @overload
    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kv_cache: KVCache | None = None,
        use_cache: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor | None, KVCache]: ...

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, KVCache]
    ):
        """Run autoregressive forward pass with optional incremental KV caching.

        Args:
            input_ids: Long tensor of token IDs with shape ``(batch_size, seq_len)``.
            targets: Optional shifted target token IDs with shape ``(batch_size, seq_len)``.
            kv_cache: Optional per-layer cached ``(k, v)`` tensors from prior steps.
            use_cache: When ``True``, return updated per-layer KV cache as a 3rd element.

        Returns:
            ``(logits, loss)`` when ``use_cache=False``, or ``(logits, loss, present_kv_cache)``
            when ``use_cache=True``. ``logits`` has shape ``(batch_size, seq_len, vocab_size)``
            and ``loss`` is scalar cross-entropy ignoring ``config.pad_token_id`` (or ``None``).
        """
        if input_ids.ndim != 2:
            raise ValueError(f"Expected 2D input_ids (batch, seq_len), got shape {input_ids.shape}")
        batch_size, seq_len = input_ids.shape
        if seq_len == 0:
            raise ValueError("input_ids sequence length must be >= 1")

        past_len = 0
        if kv_cache is not None:
            if len(kv_cache) != self.config.n_layers:
                raise ValueError(
                    f"kv_cache length ({len(kv_cache)}) must match n_layers "
                    f"({self.config.n_layers})"
                )
            past_len = kv_cache[0][0].size(2)
            for layer_idx, (past_k, past_v) in enumerate(kv_cache):
                if past_k.shape != past_v.shape or past_k.size(0) != batch_size:
                    raise ValueError(
                        f"kv_cache layer {layer_idx} shape mismatch: "
                        f"k={tuple(past_k.shape)}, v={tuple(past_v.shape)}, batch={batch_size}"
                    )
                if past_k.size(2) != past_len:
                    raise ValueError(
                        f"kv_cache layer {layer_idx} cache_len ({past_k.size(2)}) != "
                        f"layer 0 cache_len ({past_len})"
                    )

        total_len = past_len + seq_len
        if total_len > self.config.max_seq_len:
            raise ValueError(
                f"Total sequence length {total_len} (past_len={past_len} + seq_len={seq_len}) "
                f"exceeds model max_seq_len ({self.config.max_seq_len})"
            )

        hidden = self.token_embedding(input_ids)
        rope_cos: torch.Tensor | None = None
        rope_sin: torch.Tensor | None = None
        if self.position_embedding is not None:
            positions = torch.arange(past_len, total_len, device=input_ids.device)
            hidden = hidden + self.position_embedding(positions)
        else:
            assert self.rope_cos is not None and self.rope_sin is not None
            rope_cos = self.rope_cos[past_len:total_len]
            rope_sin = self.rope_sin[past_len:total_len]

        hidden = self.embed_dropout(hidden)

        present_kv_cache: KVCache = []
        for layer_idx, block in enumerate(self.blocks):
            layer_cache = kv_cache[layer_idx] if kv_cache is not None else None
            hidden, present_kv = block(
                hidden,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                kv_cache=layer_cache,
                use_cache=use_cache,
            )
            if use_cache:
                assert present_kv is not None
                present_kv_cache.append(present_kv)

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

        if use_cache:
            return logits, loss, present_kv_cache
        return logits, loss

    def count_parameters(
        self,
        *,
        trainable_only: bool = True,
        exclude_position_embedding: bool = False,
    ) -> int:
        """Return unique parameter count (tied input/output embeddings counted once)."""
        total = sum(p.numel() for p in self.parameters() if not trainable_only or p.requires_grad)
        if (
            exclude_position_embedding
            and self.position_embedding is not None
            and (not trainable_only or self.position_embedding.weight.requires_grad)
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

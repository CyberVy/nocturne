"""Autoregressive MIDI token generation for PianoTransformer.

Strictly decoupled from audio rendering: this module loads a PianoTransformer
checkpoint, encodes optional MIDI prompts, runs autoregressive sampling
(incremental KV caching, repetition penalty, consecutive time-shift capping,
temperature, top-k, top-p, sliding-window context cropping, PAD masking,
and EOS early stopping), and returns token sequences ready for MIDI decoding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from nocturne.model import KVCache, ModelConfig, PianoTransformer
from nocturne.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    PianoTokenizer,
    TokenizerConfig,
)


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for autoregressive MIDI token sampling."""

    max_new_tokens: int = 512
    min_new_tokens: int = 0
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    repetition_window: int = 64
    max_consecutive_time_shifts: int | None = None
    use_cache: bool = True
    seed: int | None = None
    allow_eos: bool = True
    eos_token_id: int = EOS_TOKEN_ID
    pad_token_id: int = PAD_TOKEN_ID

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.min_new_tokens < 0:
            raise ValueError(f"min_new_tokens must be >= 0, got {self.min_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 when set, got {self.top_k}")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty}"
            )
        if self.repetition_window < 1:
            raise ValueError(f"repetition_window must be >= 1, got {self.repetition_window}")
        if self.max_consecutive_time_shifts is not None and self.max_consecutive_time_shifts < 1:
            raise ValueError(
                "max_consecutive_time_shifts must be >= 1 when set, "
                f"got {self.max_consecutive_time_shifts}"
            )
        if self.eos_token_id < 0:
            raise ValueError(f"eos_token_id must be >= 0, got {self.eos_token_id}")
        if self.pad_token_id < 0:
            raise ValueError(f"pad_token_id must be >= 0, got {self.pad_token_id}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GenerationConfig:
        return cls(**payload)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto' to cuda -> mps -> cpu, or return the explicitly requested device."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def load_checkpoint_for_generation(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[PianoTransformer, PianoTokenizer]:
    """Load a PianoTransformer and matching PianoTokenizer from a training checkpoint.

    Expected checkpoint payload contract:
      - ``checkpoint["model_state_dict"]``: state dict for ``PianoTransformer``
      - ``checkpoint["model_config"]``: dict passed to ``ModelConfig.from_dict(...)``
      - ``checkpoint["tokenizer_config"]``: optional dict passed to
        ``TokenizerConfig.from_dict(...)`` (defaults to ``TokenizerConfig()``)
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    resolved_device = resolve_device(device)
    checkpoint = torch.load(path, map_location=resolved_device, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict in {path}, got {type(checkpoint).__name__}")
    for required_key in ("model_config", "model_state_dict"):
        if required_key not in checkpoint:
            raise KeyError(f"Checkpoint {path} is missing required key '{required_key}'")

    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    raw_tokenizer_config = checkpoint.get("tokenizer_config")
    tokenizer_config = (
        TokenizerConfig.from_dict(raw_tokenizer_config)
        if raw_tokenizer_config is not None
        else TokenizerConfig()
    )
    tokenizer = PianoTokenizer(tokenizer_config)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"checkpoint model vocab_size ({model_config.vocab_size})"
        )

    model = PianoTransformer(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model, tokenizer


def encode_prompt_midi(
    midi_path: str | Path,
    tokenizer: PianoTokenizer,
    *,
    max_tokens: int | None = None,
) -> list[int]:
    """Encode a seed MIDI file into prompt tokens (with BOS, without EOS)."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1 when set, got {max_tokens}")
    tokens = tokenizer.encode_midi_file(midi_path, add_bos=True, add_eos=False)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    return tokens


def apply_repetition_penalty(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply sign-aware CTRL / HuggingFace repetition penalty over unique recent tokens.

    For each unique token ID present in ``recent_tokens`` (per row in the batch):
      - positive logits are divided by ``penalty``
      - non-positive logits are multiplied by ``penalty``
    """
    if not math.isfinite(penalty) or penalty < 1.0:
        raise ValueError(f"repetition_penalty must be finite and >= 1.0, got {penalty}")
    if penalty == 1.0 or recent_tokens.numel() == 0:
        return logits

    if logits.ndim == 1 and recent_tokens.ndim == 1:
        penalized = logits.to(dtype=torch.float32).clone()
        unique_tokens = recent_tokens.unique()
        scores = penalized[unique_tokens]
        penalized[unique_tokens] = torch.where(scores > 0, scores / penalty, scores * penalty)
        return penalized

    if logits.ndim != 2 or recent_tokens.ndim != 2 or logits.size(0) != recent_tokens.size(0):
        raise ValueError(
            "Expected matching 1D or 2D (batch, ...) tensors, got "
            f"logits={tuple(logits.shape)} and recent_tokens={tuple(recent_tokens.shape)}"
        )

    penalized = logits.to(dtype=torch.float32).clone()
    for row_idx in range(penalized.size(0)):
        unique_tokens = recent_tokens[row_idx].unique()
        scores = penalized[row_idx, unique_tokens]
        penalized[row_idx, unique_tokens] = torch.where(
            scores > 0, scores / penalty, scores * penalty
        )
    return penalized


def _count_trailing_time_shifts(
    sequences: torch.Tensor,
    ts_start: int,
    ts_end: int,
) -> torch.Tensor:
    """Count trailing consecutive time-shift tokens for each sequence in the batch."""
    is_ts = (sequences >= ts_start) & (sequences < ts_end)
    rev_non_ts = (~is_ts).flip(dims=[1])
    return (rev_non_ts.to(dtype=torch.long).cumsum(dim=1) == 0).sum(dim=1)


def filter_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    forbidden_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Apply forbidden-token masking, temperature scaling, top-k, and top-p filtering."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0 for logit filtering, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 when set, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    filtered = logits.to(dtype=torch.float32).clone()

    # Mask forbidden tokens before top-k / top-p so they cannot occupy probability mass.
    for token_id in forbidden_token_ids:
        filtered[..., token_id] = float("-inf")

    if temperature != 1.0:
        filtered = filtered / temperature

    vocab_size = filtered.size(-1)
    if top_k is not None and top_k < vocab_size:
        kth_values = torch.topk(filtered, k=top_k, dim=-1).values[..., -1:]
        filtered = filtered.masked_fill(filtered < kth_values, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the minimal prefix whose cumulative probability reaches top_p
        # (always retaining the single highest-probability token).
        sorted_remove = (cumulative_probs - sorted_probs) >= top_p
        sorted_remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
        filtered = torch.empty_like(filtered).scatter(-1, sorted_indices, sorted_logits)

    return filtered


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    forbidden_token_ids: Sequence[int] = (),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one next token ID per sequence from next-step logits.

    Uses greedy argmax when ``temperature == 0.0`` and multinomial sampling over
    filtered probabilities otherwise.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    if temperature == 0.0:
        masked = logits.to(dtype=torch.float32).clone()
        for token_id in forbidden_token_ids:
            masked[..., token_id] = float("-inf")
        return masked.argmax(dim=-1, keepdim=True)

    filtered = filter_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        forbidden_token_ids=forbidden_token_ids,
    )
    probs = F.softmax(filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def _prepare_prompt_batch(
    prompt_tokens: Sequence[int] | torch.Tensor | None,
    *,
    num_samples: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    if prompt_tokens is None:
        return torch.full((num_samples, 1), BOS_TOKEN_ID, dtype=torch.long, device=device)

    tensor = (
        prompt_tokens.to(device=device, dtype=torch.long)
        if isinstance(prompt_tokens, torch.Tensor)
        else torch.tensor(list(prompt_tokens), dtype=torch.long, device=device)
    )

    if tensor.ndim == 1:
        if tensor.numel() == 0:
            raise ValueError("prompt_tokens must contain at least 1 token")
        sequences = tensor.unsqueeze(0).expand(num_samples, -1).clone()
    elif tensor.ndim == 2:
        batch_size, prompt_len = tensor.shape
        if batch_size == 0 or prompt_len == 0:
            raise ValueError("prompt_tokens must have non-empty batch and sequence dimensions")
        if batch_size == 1 and num_samples > 1:
            sequences = tensor.expand(num_samples, -1).clone()
        elif num_samples in (1, batch_size):
            sequences = tensor.clone()
        else:
            raise ValueError(
                f"Cannot combine prompt batch size {batch_size} with num_samples={num_samples}"
            )
    else:
        raise ValueError(f"Expected 1D or 2D prompt_tokens, got shape {tuple(tensor.shape)}")

    min_id = int(sequences.min().item())
    max_id = int(sequences.max().item())
    if min_id < 0 or max_id >= vocab_size:
        raise ValueError(f"Prompt token IDs must be in [0, {vocab_size}), got [{min_id}, {max_id}]")
    return sequences


@torch.inference_mode()
def generate_tokens(
    model: PianoTransformer,
    prompt_tokens: Sequence[int] | torch.Tensor | None = None,
    config: GenerationConfig | None = None,
    *,
    num_samples: int = 1,
    device: str | torch.device | None = None,
    tokenizer: PianoTokenizer | None = None,
) -> list[list[int]]:
    """Generate one or more MIDI token sequences autoregressively.

    Uses incremental KV caching when ``config.use_cache=True`` (resetting and
    re-prefilling a half-window context if generation exceeds ``max_seq_len``),
    supports CTRL repetition penalty and per-sequence consecutive time-shift
    capping, always masks ``config.pad_token_id``, and stops early once every
    sequence in the batch emits ``config.eos_token_id`` (when ``allow_eos=True``).
    """
    cfg = config or GenerationConfig()
    vocab_size = model.config.vocab_size
    if cfg.pad_token_id >= vocab_size:
        raise ValueError(f"pad_token_id ({cfg.pad_token_id}) must be < vocab_size ({vocab_size})")
    if cfg.eos_token_id >= vocab_size:
        raise ValueError(f"eos_token_id ({cfg.eos_token_id}) must be < vocab_size ({vocab_size})")

    resolved_device = (
        next(model.parameters()).device if device is None else resolve_device(device)
    )
    sequences = _prepare_prompt_batch(
        prompt_tokens,
        num_samples=num_samples,
        vocab_size=vocab_size,
        device=resolved_device,
    )

    ts_start: int | None = None
    ts_end: int | None = None
    consecutive_ts: torch.Tensor | None = None
    if cfg.max_consecutive_time_shifts is not None:
        active_tokenizer = tokenizer if tokenizer is not None else PianoTokenizer()
        ts_start = active_tokenizer.time_shift_offset
        ts_end = active_tokenizer.pedal_off_id
        if ts_end > vocab_size:
            raise ValueError(
                f"Time-shift token range [{ts_start}, {ts_end}) exceeds "
                f"model vocab_size ({vocab_size})"
            )
        consecutive_ts = _count_trailing_time_shifts(sequences, ts_start, ts_end)

    generator: torch.Generator | None = None
    if cfg.seed is not None:
        generator = torch.Generator(device=resolved_device)
        generator.manual_seed(cfg.seed)

    batch_size = sequences.size(0)
    max_seq_len = model.config.max_seq_len
    finished = torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
    end_lengths = torch.full((batch_size,), -1, dtype=torch.long, device=resolved_device)

    kv_cache: KVCache | None = None
    cache_len = 0

    was_training = model.training
    model.eval()
    try:
        for step in range(cfg.max_new_tokens):
            if cfg.use_cache:
                if kv_cache is None:
                    context = sequences[:, -max_seq_len:]
                    logits, _, kv_cache = model(context, use_cache=True)
                    cache_len = context.size(1)
                elif cache_len >= max_seq_len:
                    keep_len = max(1, max_seq_len // 2)
                    context = sequences[:, -keep_len:]
                    logits, _, kv_cache = model(context, use_cache=True)
                    cache_len = context.size(1)
                else:
                    logits, _, kv_cache = model(
                        sequences[:, -1:],
                        kv_cache=kv_cache,
                        use_cache=True,
                    )
                    cache_len += 1
            else:
                context = sequences[:, -max_seq_len:]
                logits, _ = model(context)

            next_logits = logits[:, -1, :]

            if cfg.repetition_penalty > 1.0:
                recent = sequences[:, -cfg.repetition_window :]
                next_logits = apply_repetition_penalty(
                    next_logits, recent, cfg.repetition_penalty
                )

            if consecutive_ts is not None:
                assert (
                    ts_start is not None
                    and ts_end is not None
                    and cfg.max_consecutive_time_shifts is not None
                )
                blocked_rows = consecutive_ts >= cfg.max_consecutive_time_shifts
                next_logits = next_logits.clone()
                next_logits[:, ts_start:ts_end] = next_logits[:, ts_start:ts_end].masked_fill(
                    blocked_rows.unsqueeze(1), float("-inf")
                )

            forbidden: list[int] = [cfg.pad_token_id]
            if not cfg.allow_eos or step < cfg.min_new_tokens:
                forbidden.append(cfg.eos_token_id)

            next_tokens = sample_next_token(
                next_logits,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                forbidden_token_ids=forbidden,
                generator=generator,
            )
            next_tokens = torch.where(finished.unsqueeze(1), cfg.pad_token_id, next_tokens)
            sequences = torch.cat([sequences, next_tokens], dim=1)

            if consecutive_ts is not None:
                assert ts_start is not None and ts_end is not None
                sampled_ids = next_tokens.squeeze(1)
                is_ts = (sampled_ids >= ts_start) & (sampled_ids < ts_end)
                consecutive_ts = torch.where(
                    is_ts, consecutive_ts + 1, torch.zeros_like(consecutive_ts)
                )

            if cfg.allow_eos:
                newly_finished = (~finished) & (next_tokens.squeeze(1) == cfg.eos_token_id)
                if bool(newly_finished.any().item()):
                    end_lengths = torch.where(newly_finished, sequences.size(1), end_lengths)
                    finished = finished | newly_finished
                if bool(finished.all().item()):
                    break
    finally:
        if was_training:
            model.train()

    results: list[list[int]] = []
    for idx in range(batch_size):
        end_len = int(end_lengths[idx].item())
        seq_tensor = sequences[idx, :end_len] if end_len >= 0 else sequences[idx]
        results.append(seq_tensor.tolist())
    return results

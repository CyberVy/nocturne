"""Autoregressive MIDI token generation for PianoTransformer (v2 Style + Section + CFG).

Strictly decoupled from audio rendering: this module loads a PianoTransformer
checkpoint, encodes optional MIDI prompts, runs autoregressive sampling
(composer/style and musical-form section prefix conditioning, automatic
ending-phase transition, batched Classifier-Free Guidance, incremental KV
caching with prefix-preserving sliding-window resets, repetition penalty,
sequence-level DRY anti-loop penalty, consecutive time-shift capping,
temperature, top-k, top-p, control-token masking, and EOS early stopping),
and returns token sequences ready for MIDI decoding.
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
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    PianoTokenizer,
    TokenizerConfig,
)

_DRY_MAX_PENALTY = 1e6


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
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 8
    dry_penalty_last_n: int = 2048
    max_consecutive_time_shifts: int | None = None
    style: str = "uncond"
    section: str | None = None
    length: str | None = None
    auto_ending: bool = False
    target_ending_ratio: float = 0.80
    target_duration_sec: float | None = None
    cfg_scale: float = 1.0
    cfg_max_tokens: int | None = None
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
        if not math.isfinite(self.dry_multiplier) or self.dry_multiplier < 0.0:
            raise ValueError(
                f"dry_multiplier must be finite and >= 0.0, got {self.dry_multiplier}"
            )
        if not math.isfinite(self.dry_base) or self.dry_base < 1.0:
            raise ValueError(f"dry_base must be finite and >= 1.0, got {self.dry_base}")
        if self.dry_allowed_length < 1:
            raise ValueError(f"dry_allowed_length must be >= 1, got {self.dry_allowed_length}")
        if self.dry_penalty_last_n < 1:
            raise ValueError(f"dry_penalty_last_n must be >= 1, got {self.dry_penalty_last_n}")
        if self.max_consecutive_time_shifts is not None and self.max_consecutive_time_shifts < 1:
            raise ValueError(
                "max_consecutive_time_shifts must be >= 1 when set, "
                f"got {self.max_consecutive_time_shifts}"
            )
        if not (0.0 <= self.target_ending_ratio <= 1.0):
            raise ValueError(
                f"target_ending_ratio must be in [0.0, 1.0], got {self.target_ending_ratio}"
            )
        if self.target_duration_sec is not None and (
            not math.isfinite(self.target_duration_sec) or self.target_duration_sec <= 0.0
        ):
            raise ValueError(
                "target_duration_sec must be finite and > 0.0 when set, "
                f"got {self.target_duration_sec}"
            )
        if not math.isfinite(self.cfg_scale) or self.cfg_scale < 1.0:
            raise ValueError(f"cfg_scale must be finite and >= 1.0, got {self.cfg_scale}")
        if self.cfg_max_tokens is not None and self.cfg_max_tokens < 1:
            raise ValueError(
                f"cfg_max_tokens must be >= 1 when set, got {self.cfg_max_tokens}"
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
    """Encode a seed MIDI file into prompt tokens (``[BOS, events...]``, without style or EOS)."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1 when set, got {max_tokens}")
    tokens = tokenizer.encode_midi_file(midi_path, add_bos=True, add_eos=False, style=None)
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


def _dry_suffix_match_lengths(
    seq: list[int],
    allowed_length: int,
    max_scan_len: int,
) -> dict[int, int]:
    """Map each candidate next token to its longest repeated suffix match >= allowed_length."""
    n = len(seq)
    if n <= allowed_length:
        return {}
    last_tok = seq[-1]
    prev_tok = seq[-2] if allowed_length >= 2 else None
    cand_max: dict[int, int] = {}
    pos = allowed_length - 1
    end = n - 1
    while True:
        try:
            idx = seq.index(last_tok, pos, end)
        except ValueError:
            break
        pos = idx + 1
        if prev_tok is not None and seq[idx - 1] != prev_tok:
            continue
        match_len = 1
        limit = min(idx + 1, max_scan_len)
        while match_len < limit and seq[idx - match_len] == seq[n - 1 - match_len]:
            match_len += 1
        if match_len >= allowed_length:
            cand = seq[idx + 1]
            if match_len > cand_max.get(cand, 0):
                cand_max[cand] = match_len
    return cand_max


def apply_dry_penalty(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor,
    *,
    multiplier: float,
    base: float = 1.75,
    allowed_length: int = 8,
    note_on_range: tuple[int, int] | None = None,
    exempt_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Apply sequence-level DRY (Don't Repeat Yourself) anti-loop penalty to logits.

    For every candidate token ``c`` whose emission would extend an earlier repeated
    suffix of length ``match_len >= allowed_length`` within ``recent_tokens``:

        ``logits[c] -= multiplier * (base ** (match_len - allowed_length))``

    When ``note_on_range=(start, end)`` is provided, checks both the raw token stream
    and the filtered ``NOTE_ON`` pitch subsequence (keeping the longest match per
    candidate token) so pitch loops with velocity/duration/timing jitter are caught.
    Tokens in ``exempt_token_ids`` (such as EOS and PAD) are never penalized.
    """
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError(f"dry_multiplier must be finite and >= 0.0, got {multiplier}")
    if not math.isfinite(base) or base < 1.0:
        raise ValueError(f"dry_base must be finite and >= 1.0, got {base}")
    if allowed_length < 1:
        raise ValueError(f"dry_allowed_length must be >= 1, got {allowed_length}")
    if multiplier == 0.0 or recent_tokens.numel() == 0:
        return logits

    is_1d = logits.ndim == 1 and recent_tokens.ndim == 1
    if not is_1d and (
        logits.ndim != 2 or recent_tokens.ndim != 2 or logits.size(0) != recent_tokens.size(0)
    ):
        raise ValueError(
            "Expected matching 1D or 2D (batch, ...) tensors, got "
            f"logits={tuple(logits.shape)} and recent_tokens={tuple(recent_tokens.shape)}"
        )

    penalty_cap = max(_DRY_MAX_PENALTY, multiplier)
    if base == 1.0 or multiplier >= penalty_cap:
        max_scan_len = allowed_length
    else:
        max_scan_len = allowed_length + math.ceil(math.log(penalty_cap / multiplier, base))

    vocab_size = logits.size(-1)
    exempt_set = set(exempt_token_ids)
    rows: list[list[int]] = [recent_tokens.tolist()] if is_1d else recent_tokens.tolist()

    row_penalties: list[dict[int, float]] = []
    any_penalty = False
    for row in rows:
        matches = _dry_suffix_match_lengths(row, allowed_length, max_scan_len)
        if note_on_range is not None:
            note_start, note_end = note_on_range
            pitches = [tok for tok in row if note_start <= tok < note_end]
            pitch_matches = _dry_suffix_match_lengths(pitches, allowed_length, max_scan_len)
            for cand, match_len in pitch_matches.items():
                if match_len > matches.get(cand, 0):
                    matches[cand] = match_len

        penalties: dict[int, float] = {}
        for cand, match_len in matches.items():
            if cand in exempt_set or not (0 <= cand < vocab_size):
                continue
            penalties[cand] = min(
                penalty_cap, multiplier * (base ** (match_len - allowed_length))
            )
        if penalties:
            any_penalty = True
        row_penalties.append(penalties)

    if not any_penalty:
        return logits

    penalized = logits.to(dtype=torch.float32).clone()
    if is_1d:
        indices = torch.tensor(list(row_penalties[0].keys()), dtype=torch.long, device=logits.device)
        deltas = torch.tensor(
            list(row_penalties[0].values()), dtype=torch.float32, device=logits.device
        )
        penalized[indices] -= deltas
        return penalized

    for row_idx, penalties in enumerate(row_penalties):
        if not penalties:
            continue
        indices = torch.tensor(list(penalties.keys()), dtype=torch.long, device=logits.device)
        deltas = torch.tensor(list(penalties.values()), dtype=torch.float32, device=logits.device)
        penalized[row_idx, indices] -= deltas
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


def _compute_elapsed_ms(
    sequences: torch.Tensor,
    ts_start: int,
    ts_end: int,
    step_ms: int,
) -> torch.Tensor:
    """Compute elapsed musical time in milliseconds per sequence from TIME_SHIFT tokens."""
    is_ts = (sequences >= ts_start) & (sequences < ts_end)
    deltas = torch.where(is_ts, (sequences - ts_start + 1) * step_ms, 0)
    return deltas.sum(dim=1, dtype=torch.long)


def compute_sequence_duration_sec(
    token_ids: Sequence[int],
    tokenizer: PianoTokenizer,
) -> float:
    """Compute elapsed musical duration in seconds from TIME_SHIFT tokens up to EOS."""
    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    step_ms = tokenizer.config.time_step_ms
    total_ms = 0
    for raw_token in token_ids:
        token_id = int(raw_token)
        if token_id == tokenizer.eos_id:
            break
        if ts_start <= token_id < ts_end:
            total_ms += (token_id - ts_start + 1) * step_ms
    return total_ms / 1000.0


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


def _build_context_window(
    sequences: torch.Tensor,
    tail_start: int,
    prefix_len: int,
) -> torch.Tensor:
    """Return `[prefix_tokens] + sequences[:, tail_start:]` preserving style/section prefixes."""
    if tail_start <= prefix_len:
        return sequences
    return torch.cat([sequences[:, :prefix_len], sequences[:, tail_start:]], dim=1)


def _build_cfg_batch(cond_window: torch.Tensor, style_uncond_id: int) -> torch.Tensor:
    """Stack conditional and unconditional context windows `[cond; uncond]` along the batch dim."""
    uncond_window = cond_window.clone()
    uncond_window[:, 0] = style_uncond_id
    return torch.cat([cond_window, uncond_window], dim=0)


def _target_section_for_step(
    step: int,
    *,
    max_new_tokens: int,
    base_section_id: int,
    auto_ending: bool,
    target_ending_ratio: float,
    auto_arc: bool,
    tokenizer: PianoTokenizer,
) -> int:
    """Resolve the active SECTION_* token ID for generation step ``step``."""
    if not auto_ending:
        return base_section_id
    assert (
        tokenizer.section_opening_id is not None
        and tokenizer.section_development_id is not None
        and tokenizer.section_recap_id is not None
        and tokenizer.section_ending_id is not None
    )
    ending_step = int(max_new_tokens * target_ending_ratio)
    if step >= ending_step:
        return tokenizer.section_ending_id
    if not auto_arc:
        return base_section_id
    ratio = step / float(ending_step)
    if ratio < 0.30:
        return tokenizer.section_opening_id
    if ratio < 0.70:
        return tokenizer.section_development_id
    return tokenizer.section_recap_id


def _target_section_for_duration(
    elapsed_ms: int,
    *,
    target_duration_ms: float,
    base_section_id: int,
    auto_ending: bool,
    target_ending_ratio: float,
    auto_arc: bool,
    tokenizer: PianoTokenizer,
) -> int:
    """Resolve the active SECTION_* token ID from real-time elapsed musical milliseconds."""
    if not auto_ending:
        return base_section_id
    assert (
        tokenizer.section_opening_id is not None
        and tokenizer.section_development_id is not None
        and tokenizer.section_recap_id is not None
        and tokenizer.section_ending_id is not None
    )
    ending_ms = target_duration_ms * target_ending_ratio
    if elapsed_ms >= ending_ms:
        return tokenizer.section_ending_id
    if not auto_arc:
        return base_section_id
    ratio = elapsed_ms / ending_ms
    if ratio < 0.30:
        return tokenizer.section_opening_id
    if ratio < 0.70:
        return tokenizer.section_development_id
    return tokenizer.section_recap_id


def _prepare_prompt_batch(
    prompt_tokens: Sequence[int] | torch.Tensor | None,
    *,
    style_token_id: int,
    section_token_id: int | None,
    length_token_id: int | None = None,
    tokenizer: PianoTokenizer,
    num_samples: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize prompt tokens into ``[style, (section,) (length,) ...]`` prefix layout."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    prefix_ids = [style_token_id]
    if section_token_id is not None:
        prefix_ids.append(section_token_id)
    if length_token_id is not None:
        prefix_ids.append(length_token_id)
    if prompt_tokens is None:
        base = torch.tensor([*prefix_ids, tokenizer.bos_id], dtype=torch.long, device=device)
        return base.unsqueeze(0).expand(num_samples, -1).clone()

    tensor = (
        prompt_tokens.to(device=device, dtype=torch.long)
        if isinstance(prompt_tokens, torch.Tensor)
        else torch.tensor(list(prompt_tokens), dtype=torch.long, device=device)
    )

    if tensor.ndim == 1:
        if tensor.numel() == 0:
            raise ValueError("prompt_tokens must contain at least 1 token")
        min_id = int(tensor.min().item())
        max_id = int(tensor.max().item())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"Prompt token IDs must be in [0, {vocab_size}), got [{min_id}, {max_id}]"
            )
        if tokenizer.is_style_token(int(tensor[0].item())):
            tensor = tensor[1:]
            if tensor.numel() == 0:
                raise ValueError("prompt_tokens must contain at least 1 token after style prefix")
        if tokenizer.has_section_tokens and tokenizer.is_section_token(int(tensor[0].item())):
            tensor = tensor[1:]
            if tensor.numel() == 0:
                raise ValueError(
                    "prompt_tokens must contain at least 1 token after section prefix"
                )
        if tokenizer.has_length_tokens and tokenizer.is_length_token(int(tensor[0].item())):
            tensor = tensor[1:]
            if tensor.numel() == 0:
                raise ValueError(
                    "prompt_tokens must contain at least 1 token after length prefix"
                )
        body = tensor.unsqueeze(0).expand(num_samples, -1)
    elif tensor.ndim == 2:
        batch_size, prompt_len = tensor.shape
        if batch_size == 0 or prompt_len == 0:
            raise ValueError("prompt_tokens must have non-empty batch and sequence dimensions")
        min_id = int(tensor.min().item())
        max_id = int(tensor.max().item())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"Prompt token IDs must be in [0, {vocab_size}), got [{min_id}, {max_id}]"
            )
        if batch_size == 1 and num_samples > 1:
            body = tensor.expand(num_samples, -1)
        elif num_samples in (1, batch_size):
            body = tensor
        else:
            raise ValueError(
                f"Cannot combine prompt batch size {batch_size} with num_samples={num_samples}"
            )
        first_col = body[:, 0]
        starts_with_style = (first_col >= tokenizer.style_offset) & (
            first_col < tokenizer.note_on_offset
        )
        if bool(starts_with_style.all().item()):
            body = body[:, 1:]
            if body.size(1) == 0:
                raise ValueError("prompt_tokens must contain at least 1 token after style prefix")
        elif bool(starts_with_style.any().item()):
            raise ValueError("2D prompt_tokens must either all start with a style token or none")

        if tokenizer.has_section_tokens:
            sec_col = body[:, 0]
            sec_end = tokenizer.section_offset + tokenizer.config.num_sections
            starts_with_sec = (sec_col >= tokenizer.section_offset) & (sec_col < sec_end)
            if bool(starts_with_sec.all().item()):
                body = body[:, 1:]
                if body.size(1) == 0:
                    raise ValueError(
                        "prompt_tokens must contain at least 1 token after section prefix"
                    )
            elif bool(starts_with_sec.any().item()):
                raise ValueError(
                    "2D prompt_tokens must either all start with a section token or none"
                )

        if tokenizer.has_length_tokens:
            len_col = body[:, 0]
            len_end = tokenizer.length_offset + tokenizer.config.num_lengths
            starts_with_len = (len_col >= tokenizer.length_offset) & (len_col < len_end)
            if bool(starts_with_len.all().item()):
                body = body[:, 1:]
                if body.size(1) == 0:
                    raise ValueError(
                        "prompt_tokens must contain at least 1 token after length prefix"
                    )
            elif bool(starts_with_len.any().item()):
                raise ValueError(
                    "2D prompt_tokens must either all start with a length token or none"
                )
    else:
        raise ValueError(f"Expected 1D or 2D prompt_tokens, got shape {tuple(tensor.shape)}")

    prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0).expand(
        body.size(0), -1
    )
    return torch.cat([prefix, body], dim=1)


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
    """Generate one or more v2 MIDI token sequences autoregressively.

    Prefixes every sequence with its resolved style token (and musical-form section
    token when the tokenizer includes ``SECTION_*`` tokens: ``[STYLE, SECTION, BOS, ...]``),
    supports ``auto_ending`` phase transition into ``SECTION_ENDING`` near
    ``target_ending_ratio``, supports batched Classifier-Free Guidance, uses incremental
    KV caching with prefix-preserving sliding-window resets past ``max_seq_len``, applies
    CTRL repetition penalty and consecutive time-shift capping, suppresses PAD/BOS/style/
    section control tokens, and stops early once every sequence emits ``EOS``.
    """
    cfg = config or GenerationConfig()
    active_tokenizer = tokenizer if tokenizer is not None else PianoTokenizer()
    vocab_size = model.config.vocab_size
    if cfg.pad_token_id >= vocab_size:
        raise ValueError(f"pad_token_id ({cfg.pad_token_id}) must be < vocab_size ({vocab_size})")
    if cfg.eos_token_id >= vocab_size:
        raise ValueError(f"eos_token_id ({cfg.eos_token_id}) must be < vocab_size ({vocab_size})")
    if active_tokenizer.bos_id >= vocab_size:
        raise ValueError(f"bos_id ({active_tokenizer.bos_id}) must be < vocab_size ({vocab_size})")
    if active_tokenizer.note_on_offset > vocab_size:
        raise ValueError(
            f"Tokenizer style token range [{active_tokenizer.style_offset}, "
            f"{active_tokenizer.note_on_offset}) exceeds model vocab_size ({vocab_size})"
        )

    has_sections = active_tokenizer.has_section_tokens
    if has_sections and (
        active_tokenizer.section_offset + active_tokenizer.config.num_sections > vocab_size
    ):
        raise ValueError(
            f"Tokenizer section tokens exceed model vocab_size ({vocab_size})"
        )
    has_countdowns = active_tokenizer.has_countdown_tokens
    if has_countdowns and (
        active_tokenizer.countdown_offset + active_tokenizer.config.num_countdowns > vocab_size
    ):
        raise ValueError(
            f"Tokenizer countdown tokens exceed model vocab_size ({vocab_size})"
        )
    has_lengths = active_tokenizer.has_length_tokens
    if has_lengths and (
        active_tokenizer.length_offset + active_tokenizer.config.num_lengths > vocab_size
    ):
        raise ValueError(f"Tokenizer length tokens exceed model vocab_size ({vocab_size})")
    if not has_sections and (
        cfg.section is not None or cfg.auto_ending or cfg.target_duration_sec is not None
    ):
        raise ValueError(
            "Checkpoint tokenizer does not include SECTION_* tokens; "
            "cannot use section, auto_ending, or target_duration_sec conditioning"
        )
    if not has_lengths and cfg.length is not None:
        raise ValueError(
            "Checkpoint tokenizer does not include LENGTH_* tokens; "
            "cannot use length conditioning"
        )

    style_token_id = active_tokenizer.composer_to_style_token(cfg.style)
    style_uncond_id = active_tokenizer.style_uncond_id
    use_cfg = cfg.cfg_scale > 1.0 and style_token_id != style_uncond_id

    effective_auto_ending = cfg.auto_ending or (
        has_sections and cfg.target_duration_sec is not None
    )
    section_token_id: int | None = None
    auto_arc = False
    if has_sections:
        if cfg.section is None:
            auto_arc = effective_auto_ending
            initial_section = "opening" if effective_auto_ending else "unspec"
        else:
            initial_section = cfg.section
        section_token_id = active_tokenizer.section_to_token(initial_section)

    length_token_id: int | None = (
        active_tokenizer.length_to_token(cfg.length) if has_lengths else None
    )

    prefix_len = 1 + int(has_sections) + int(has_lengths)
    resolved_device = next(model.parameters()).device if device is None else resolve_device(device)
    sequences = _prepare_prompt_batch(
        prompt_tokens,
        style_token_id=style_token_id,
        section_token_id=section_token_id,
        length_token_id=length_token_id,
        tokenizer=active_tokenizer,
        num_samples=num_samples,
        vocab_size=vocab_size,
        device=resolved_device,
    )

    ts_start = active_tokenizer.time_shift_offset
    ts_end = active_tokenizer.pedal_off_id
    step_ms = active_tokenizer.config.time_step_ms
    needs_ts_tracking = (
        cfg.max_consecutive_time_shifts is not None or cfg.target_duration_sec is not None
    )
    if needs_ts_tracking and ts_end > vocab_size:
        raise ValueError(
            f"Time-shift token range [{ts_start}, {ts_end}) exceeds "
            f"model vocab_size ({vocab_size})"
        )
    consecutive_ts: torch.Tensor | None = (
        _count_trailing_time_shifts(sequences, ts_start, ts_end)
        if cfg.max_consecutive_time_shifts is not None
        else None
    )
    elapsed_ms: torch.Tensor | None = (
        _compute_elapsed_ms(sequences, ts_start, ts_end, step_ms)
        if cfg.target_duration_sec is not None
        else None
    )
    target_duration_ms = (
        cfg.target_duration_sec * 1000.0 if cfg.target_duration_sec is not None else None
    )

    forbidden_ids: list[int] = [
        cfg.pad_token_id,
        active_tokenizer.bos_id,
        *range(active_tokenizer.style_offset, active_tokenizer.note_on_offset),
    ]
    if has_sections:
        forbidden_ids.extend(
            range(
                active_tokenizer.section_offset,
                active_tokenizer.section_offset + active_tokenizer.config.num_sections,
            )
        )
    if has_countdowns:
        forbidden_ids.extend(
            range(
                active_tokenizer.countdown_offset,
                active_tokenizer.countdown_offset + active_tokenizer.config.num_countdowns,
            )
        )
    if has_lengths:
        forbidden_ids.extend(
            range(
                active_tokenizer.length_offset,
                active_tokenizer.length_offset + active_tokenizer.config.num_lengths,
            )
        )
    base_forbidden = tuple(dict.fromkeys(forbidden_ids))
    forbidden_with_eos = (*base_forbidden, cfg.eos_token_id)

    generator: torch.Generator | None = None
    if cfg.seed is not None:
        generator = torch.Generator(device=resolved_device)
        generator.manual_seed(cfg.seed)

    has_live_countdown = has_countdowns and target_duration_ms is not None
    batch_size = sequences.size(0)
    if has_live_countdown and batch_size > 1:
        # Each sample crosses 30s/15s/5s remaining at its own step, so run rows independently
        # to keep exact inline countdown positions and KV caches without ragged padding.
        results: list[list[int]] = []
        for row_idx in range(batch_size):
            row_out = _generate_batch_sequences(
                model=model,
                sequences=sequences[row_idx : row_idx + 1],
                cfg=cfg,
                active_tokenizer=active_tokenizer,
                resolved_device=resolved_device,
                style_uncond_id=style_uncond_id,
                use_cfg=use_cfg,
                has_sections=has_sections,
                effective_auto_ending=effective_auto_ending,
                section_token_id=section_token_id,
                auto_arc=auto_arc,
                prefix_len=prefix_len,
                ts_start=ts_start,
                ts_end=ts_end,
                step_ms=step_ms,
                consecutive_ts=(
                    consecutive_ts[row_idx : row_idx + 1] if consecutive_ts is not None else None
                ),
                elapsed_ms=(
                    elapsed_ms[row_idx : row_idx + 1] if elapsed_ms is not None else None
                ),
                target_duration_ms=target_duration_ms,
                has_live_countdown=True,
                base_forbidden=base_forbidden,
                forbidden_with_eos=forbidden_with_eos,
                generator=generator,
            )
            results.extend(row_out)
        return results

    return _generate_batch_sequences(
        model=model,
        sequences=sequences,
        cfg=cfg,
        active_tokenizer=active_tokenizer,
        resolved_device=resolved_device,
        style_uncond_id=style_uncond_id,
        use_cfg=use_cfg,
        has_sections=has_sections,
        effective_auto_ending=effective_auto_ending,
        section_token_id=section_token_id,
        auto_arc=auto_arc,
        prefix_len=prefix_len,
        ts_start=ts_start,
        ts_end=ts_end,
        step_ms=step_ms,
        consecutive_ts=consecutive_ts,
        elapsed_ms=elapsed_ms,
        target_duration_ms=target_duration_ms,
        has_live_countdown=has_live_countdown,
        base_forbidden=base_forbidden,
        forbidden_with_eos=forbidden_with_eos,
        generator=generator,
    )


def _generate_batch_sequences(
    *,
    model: PianoTransformer,
    sequences: torch.Tensor,
    cfg: GenerationConfig,
    active_tokenizer: PianoTokenizer,
    resolved_device: torch.device,
    style_uncond_id: int,
    use_cfg: bool,
    has_sections: bool,
    effective_auto_ending: bool,
    section_token_id: int | None,
    auto_arc: bool,
    prefix_len: int,
    ts_start: int,
    ts_end: int,
    step_ms: int,
    consecutive_ts: torch.Tensor | None,
    elapsed_ms: torch.Tensor | None,
    target_duration_ms: float | None,
    has_live_countdown: bool,
    base_forbidden: tuple[int, ...],
    forbidden_with_eos: tuple[int, ...],
    generator: torch.Generator | None,
) -> list[list[int]]:
    batch_size = sequences.size(0)
    max_seq_len = model.config.max_seq_len
    window_keep_len = min(max_seq_len, max(prefix_len + 1, max_seq_len // 2))
    tail_start = max(prefix_len, sequences.size(1) - (max_seq_len - prefix_len))
    finished = torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
    end_lengths = torch.full((batch_size,), -1, dtype=torch.long, device=resolved_device)

    current_section_ids = (
        torch.full((batch_size,), section_token_id, dtype=torch.long, device=resolved_device)
        if section_token_id is not None
        else None
    )
    countdown_schedule = active_tokenizer.countdown_schedule_ms if has_live_countdown else ()
    next_cd_idx = len(countdown_schedule)
    if has_live_countdown and countdown_schedule:
        assert batch_size == 1 and target_duration_ms is not None and elapsed_ms is not None
        initial_remaining_ms = target_duration_ms - float(elapsed_ms[0].item())
        next_cd_idx = 0
        while (
            next_cd_idx < len(countdown_schedule) - 1
            and initial_remaining_ms < countdown_schedule[next_cd_idx][1]
        ):
            next_cd_idx += 1

    active_cfg = use_cfg
    kv_cache: KVCache | None = None
    cached_seq_len = 0

    was_training = model.training
    model.eval()
    try:
        for step in range(cfg.max_new_tokens):
            if active_cfg and cfg.cfg_max_tokens is not None and step >= cfg.cfg_max_tokens:
                active_cfg = False
                if kv_cache is not None:
                    kv_cache = [(k[:batch_size], v[:batch_size]) for k, v in kv_cache]

            if has_live_countdown and not bool(finished[0].item()):
                assert target_duration_ms is not None and elapsed_ms is not None
                remaining_ms = target_duration_ms - float(elapsed_ms[0].item())
                while (
                    next_cd_idx < len(countdown_schedule)
                    and remaining_ms <= countdown_schedule[next_cd_idx][1]
                ):
                    cd_token_id = countdown_schedule[next_cd_idx][0]
                    cd_col = torch.full(
                        (1, 1), cd_token_id, dtype=torch.long, device=resolved_device
                    )
                    sequences = torch.cat([sequences, cd_col], dim=1)
                    next_cd_idx += 1

            if has_sections and effective_auto_ending:
                assert section_token_id is not None and current_section_ids is not None
                if target_duration_ms is not None:
                    assert elapsed_ms is not None
                    desired_list = [
                        _target_section_for_duration(
                            int(elapsed_ms[row_idx].item()),
                            target_duration_ms=target_duration_ms,
                            base_section_id=section_token_id,
                            auto_ending=True,
                            target_ending_ratio=cfg.target_ending_ratio,
                            auto_arc=auto_arc,
                            tokenizer=active_tokenizer,
                        )
                        for row_idx in range(batch_size)
                    ]
                    desired_section_ids = torch.tensor(
                        desired_list, dtype=torch.long, device=resolved_device
                    )
                    desired_section_ids = torch.where(
                        finished, current_section_ids, desired_section_ids
                    )
                else:
                    desired_id = _target_section_for_step(
                        step,
                        max_new_tokens=cfg.max_new_tokens,
                        base_section_id=section_token_id,
                        auto_ending=True,
                        target_ending_ratio=cfg.target_ending_ratio,
                        auto_arc=auto_arc,
                        tokenizer=active_tokenizer,
                    )
                    desired_section_ids = torch.where(
                        finished,
                        current_section_ids,
                        torch.full_like(current_section_ids, desired_id),
                    )
                if bool((desired_section_ids != current_section_ids).any().item()):
                    sequences[:, 1] = desired_section_ids
                    current_section_ids = desired_section_ids
                    kv_cache = None

            window_len = prefix_len + (sequences.size(1) - tail_start)
            if window_len > max_seq_len:
                tail_start = sequences.size(1) - max(0, window_keep_len - prefix_len)
                kv_cache = None

            if cfg.use_cache:
                if kv_cache is None:
                    context = _build_context_window(sequences, tail_start, prefix_len)
                    model_input = (
                        _build_cfg_batch(context, style_uncond_id) if active_cfg else context
                    )
                    logits, _, kv_cache = model(model_input, use_cache=True)
                else:
                    new_tokens = sequences[:, cached_seq_len:]
                    model_input = (
                        torch.cat([new_tokens, new_tokens], dim=0) if active_cfg else new_tokens
                    )
                    logits, _, kv_cache = model(model_input, kv_cache=kv_cache, use_cache=True)
                cached_seq_len = sequences.size(1)
            else:
                context = _build_context_window(sequences, tail_start, prefix_len)
                model_input = (
                    _build_cfg_batch(context, style_uncond_id) if active_cfg else context
                )
                logits, _ = model(model_input)

            last_logits = logits[:, -1, :]
            if active_cfg:
                step_cfg_scale = (
                    1.0 + (cfg.cfg_scale - 1.0) * (1.0 - step / float(cfg.cfg_max_tokens))
                    if cfg.cfg_max_tokens is not None
                    else cfg.cfg_scale
                )
                cond_logits, uncond_logits = last_logits.float().chunk(2, dim=0)
                next_logits = uncond_logits + step_cfg_scale * (cond_logits - uncond_logits)
            else:
                next_logits = last_logits

            if cfg.repetition_penalty > 1.0:
                recent = sequences[:, -cfg.repetition_window :]
                next_logits = apply_repetition_penalty(next_logits, recent, cfg.repetition_penalty)

            if cfg.dry_multiplier > 0.0:
                dry_recent = sequences[:, -cfg.dry_penalty_last_n :]
                note_on_range = (
                    (active_tokenizer.note_on_offset, active_tokenizer.duration_offset)
                    if active_tokenizer.duration_offset <= model.config.vocab_size
                    else None
                )
                next_logits = apply_dry_penalty(
                    next_logits,
                    dry_recent,
                    multiplier=cfg.dry_multiplier,
                    base=cfg.dry_base,
                    allowed_length=cfg.dry_allowed_length,
                    note_on_range=note_on_range,
                    exempt_token_ids=(cfg.eos_token_id, cfg.pad_token_id),
                )

            if consecutive_ts is not None:
                assert cfg.max_consecutive_time_shifts is not None
                blocked_rows = consecutive_ts >= cfg.max_consecutive_time_shifts
                next_logits = next_logits.clone()
                next_logits[:, ts_start:ts_end] = next_logits[:, ts_start:ts_end].masked_fill(
                    blocked_rows.unsqueeze(1), float("-inf")
                )

            forbidden = (
                forbidden_with_eos
                if (not cfg.allow_eos or step < cfg.min_new_tokens)
                else base_forbidden
            )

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

            if consecutive_ts is not None or elapsed_ms is not None:
                sampled_ids = next_tokens.squeeze(1)
                is_ts = (sampled_ids >= ts_start) & (sampled_ids < ts_end)
                if consecutive_ts is not None:
                    consecutive_ts = torch.where(
                        is_ts, consecutive_ts + 1, torch.zeros_like(consecutive_ts)
                    )
                if elapsed_ms is not None:
                    elapsed_ms = elapsed_ms + torch.where(
                        is_ts, (sampled_ids - ts_start + 1) * step_ms, 0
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

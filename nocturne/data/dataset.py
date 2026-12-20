"""Compact uint16 v2 token shard storage and PyTorch causal sequence Dataset."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from nocturne.data.maestro import VALID_SPLITS
from nocturne.tokenizer import PianoTokenizer, TokenizerConfig

SHARD_FORMAT_VERSION = "v2"
SHARD_METADATA_FILENAME = "metadata.json"
UINT16_MAX = int(np.iinfo(np.uint16).max)


@dataclass(frozen=True)
class SplitShardStats:
    """Index and summary metadata for a single tokenized dataset split."""

    split: str
    tokens_file: str
    offsets_file: str
    styles_file: str
    num_sequences: int
    total_tokens: int
    avg_sequence_length: float
    min_sequence_length: int
    max_sequence_length: int
    style_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SplitShardStats:
        return cls(
            split=str(payload["split"]),
            tokens_file=str(payload["tokens_file"]),
            offsets_file=str(payload["offsets_file"]),
            styles_file=str(payload["styles_file"]),
            num_sequences=int(payload["num_sequences"]),
            total_tokens=int(payload["total_tokens"]),
            avg_sequence_length=float(payload["avg_sequence_length"]),
            min_sequence_length=int(payload["min_sequence_length"]),
            max_sequence_length=int(payload["max_sequence_length"]),
            style_counts={str(k): int(v) for k, v in payload["style_counts"].items()},
        )


@dataclass(frozen=True)
class TokenDatasetMetadata:
    """Top-level manifest for a directory of tokenized uint16 split shards."""

    format_version: str
    tokenizer_config: TokenizerConfig
    vocab_size: int
    splits: dict[str, SplitShardStats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "tokenizer_config": self.tokenizer_config.to_dict(),
            "vocab_size": self.vocab_size,
            "splits": {name: stats.to_dict() for name, stats in self.splits.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TokenDatasetMetadata:
        version = str(payload.get("format_version", ""))
        if version != SHARD_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported shard format version '{version}'; expected '{SHARD_FORMAT_VERSION}'"
            )
        tokenizer_config = TokenizerConfig.from_dict(payload["tokenizer_config"])
        splits = {
            name: SplitShardStats.from_dict(split_payload)
            for name, split_payload in payload["splits"].items()
        }
        return cls(
            format_version=version,
            tokenizer_config=tokenizer_config,
            vocab_size=int(payload["vocab_size"]),
            splits=splits,
        )


@dataclass(frozen=True)
class TokenShard:
    """Loaded memory-mapped v2 token shard for a single dataset split."""

    split: str
    tokens: np.ndarray
    offsets: np.ndarray
    styles: np.ndarray
    tokenizer_config: TokenizerConfig
    metadata: TokenDatasetMetadata


def write_split_shard(
    output_dir: str | Path,
    split: str,
    sequences: Sequence[Sequence[int]],
    styles: Sequence[int],
    tokenizer: PianoTokenizer,
) -> SplitShardStats:
    """Write a split's sequences as uint16 tokens, int64 offsets, and uint16 style IDs."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
    vocab_size = tokenizer.vocab_size
    if vocab_size < 1 or vocab_size > UINT16_MAX + 1:
        raise ValueError(f"vocab_size {vocab_size} does not fit in uint16")
    if len(styles) != len(sequences):
        raise ValueError(
            f"Number of styles ({len(styles)}) must match number of sequences ({len(sequences)})"
        )

    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    arrays: list[np.ndarray] = []
    lengths: list[int] = []
    for seq_idx, seq in enumerate(sequences):
        arr = np.asarray(seq, dtype=np.int64)
        if arr.ndim != 1:
            raise ValueError(f"Sequence {seq_idx} must be 1D, got shape {arr.shape}")
        if arr.size > 0:
            min_tok = int(arr.min())
            max_tok = int(arr.max())
            if min_tok < 0 or max_tok >= vocab_size:
                raise ValueError(
                    f"Sequence {seq_idx} contains token out of range [0, {vocab_size}): "
                    f"min={min_tok}, max={max_tok}"
                )
        arrays.append(arr.astype(np.uint16, copy=False))
        lengths.append(int(arr.size))

    style_ids: list[int] = []
    style_id_counts: Counter[int] = Counter()
    for seq_idx, raw_style in enumerate(styles):
        style_id = int(raw_style)
        if not tokenizer.is_style_token(style_id):
            raise ValueError(
                f"Sequence {seq_idx} has invalid style token ID {style_id}; expected range "
                f"[{tokenizer.style_offset}, {tokenizer.note_on_offset})"
            )
        style_ids.append(style_id)
        style_id_counts[style_id] += 1

    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    if lengths:
        np.cumsum(lengths, dtype=np.int64, out=offsets[1:])
        tokens = np.concatenate(arrays)
        styles_arr = np.asarray(style_ids, dtype=np.uint16)
    else:
        tokens = np.empty(0, dtype=np.uint16)
        styles_arr = np.empty(0, dtype=np.uint16)

    tokens_file = f"{split}.tokens.npy"
    offsets_file = f"{split}.offsets.npy"
    styles_file = f"{split}.styles.npy"
    np.save(dest / tokens_file, tokens)
    np.save(dest / offsets_file, offsets)
    np.save(dest / styles_file, styles_arr)

    num_sequences = len(lengths)
    total_tokens = int(offsets[-1])
    avg_len = round(total_tokens / num_sequences, 2) if num_sequences > 0 else 0.0
    min_len = min(lengths) if lengths else 0
    max_len = max(lengths) if lengths else 0
    style_counts = {
        tokenizer.token_to_name(sid): count for sid, count in sorted(style_id_counts.items())
    }

    return SplitShardStats(
        split=split,
        tokens_file=tokens_file,
        offsets_file=offsets_file,
        styles_file=styles_file,
        num_sequences=num_sequences,
        total_tokens=total_tokens,
        avg_sequence_length=avg_len,
        min_sequence_length=min_len,
        max_sequence_length=max_len,
        style_counts=style_counts,
    )


def save_dataset_metadata(
    output_dir: str | Path,
    tokenizer: PianoTokenizer,
    splits: dict[str, SplitShardStats],
) -> Path:
    """Persist shard manifest and tokenizer config to metadata.json."""
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)
    metadata = TokenDatasetMetadata(
        format_version=SHARD_FORMAT_VERSION,
        tokenizer_config=tokenizer.config,
        vocab_size=tokenizer.vocab_size,
        splits=splits,
    )
    metadata_path = dest / SHARD_METADATA_FILENAME
    metadata_path.write_text(
        json.dumps(metadata.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return metadata_path


def load_dataset_metadata(token_dir: str | Path) -> TokenDatasetMetadata:
    """Load and validate metadata.json from a tokenized dataset directory."""
    metadata_path = Path(token_dir) / SHARD_METADATA_FILENAME
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing shard metadata file: {metadata_path}")
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return TokenDatasetMetadata.from_dict(payload)


def load_token_shard(token_dir: str | Path, split: str) -> TokenShard:
    """Load and validate a v2 memory-mapped token shard for ``split``."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")

    base_dir = Path(token_dir)
    metadata = load_dataset_metadata(base_dir)
    if split not in metadata.splits:
        raise KeyError(f"Split '{split}' not found in {base_dir / SHARD_METADATA_FILENAME}")

    tokenizer = PianoTokenizer(metadata.tokenizer_config)
    if tokenizer.vocab_size != metadata.vocab_size:
        raise ValueError(
            f"Metadata vocab_size ({metadata.vocab_size}) does not match "
            f"tokenizer vocab_size ({tokenizer.vocab_size})"
        )

    split_stats = metadata.splits[split]
    tokens_path = base_dir / split_stats.tokens_file
    offsets_path = base_dir / split_stats.offsets_file
    styles_path = base_dir / split_stats.styles_file

    tokens = np.load(tokens_path, mmap_mode="r")
    offsets = np.load(offsets_path)
    styles = np.load(styles_path)

    if tokens.ndim != 1 or tokens.dtype != np.uint16:
        raise ValueError(
            f"Expected 1D uint16 tokens array in {tokens_path}, "
            f"got shape={tokens.shape}, dtype={tokens.dtype}"
        )
    if (
        offsets.ndim != 1
        or offsets.size < 1
        or int(offsets[0]) != 0
        or int(offsets[-1]) != len(tokens)
        or bool(np.any(offsets[1:] < offsets[:-1]))
    ):
        raise ValueError(f"Invalid sequence offsets array in {offsets_path}")

    num_sequences = len(offsets) - 1
    if styles.ndim != 1 or styles.dtype != np.uint16 or len(styles) != num_sequences:
        raise ValueError(
            f"Expected 1D uint16 styles array of length {num_sequences} in {styles_path}, "
            f"got shape={styles.shape}, dtype={styles.dtype}"
        )
    if styles.size > 0:
        min_style = int(styles.min())
        max_style = int(styles.max())
        if min_style < tokenizer.style_offset or max_style >= tokenizer.note_on_offset:
            raise ValueError(
                f"Style token IDs in {styles_path} out of valid range "
                f"[{tokenizer.style_offset}, {tokenizer.note_on_offset}): "
                f"min={min_style}, max={max_style}"
            )

    return TokenShard(
        split=split,
        tokens=tokens,
        offsets=offsets,
        styles=styles,
        tokenizer_config=metadata.tokenizer_config,
        metadata=metadata,
    )


def valid_pitch_shift_bounds(
    tokens: np.ndarray,
    max_shift: int,
    tokenizer: PianoTokenizer,
) -> tuple[int, int]:
    """Return inclusive (min_shift, max_shift) keeping all NOTE_ON tokens inside piano range."""
    if max_shift <= 0 or tokens.size == 0:
        return (0, 0)

    note_on_mask = (tokens >= tokenizer.note_on_offset) & (tokens < tokenizer.duration_offset)
    if not np.any(note_on_mask):
        return (0, 0)

    pitches = tokens[note_on_mask].astype(np.int64) - tokenizer.note_on_offset
    min_pitch_idx = int(pitches.min())
    max_pitch_idx = int(pitches.max())

    low_shift = max(-max_shift, -min_pitch_idx)
    high_shift = min(max_shift, (tokenizer.config.num_pitches - 1) - max_pitch_idx)
    return (low_shift, high_shift)


def transpose_tokens(
    tokens: np.ndarray,
    semitones: int,
    tokenizer: PianoTokenizer,
) -> np.ndarray:
    """Shift NOTE_ON token IDs by ``semitones``, leaving all other events untouched."""
    result = np.array(tokens, dtype=np.int64, copy=True)
    if semitones == 0 or result.size == 0:
        return result

    note_on_mask = (result >= tokenizer.note_on_offset) & (result < tokenizer.duration_offset)
    if np.any(note_on_mask):
        shifted_on = result[note_on_mask] + semitones
        if np.any(
            (shifted_on < tokenizer.note_on_offset) | (shifted_on >= tokenizer.duration_offset)
        ):
            raise ValueError(f"Pitch shift {semitones} moves NOTE_ON outside piano range")
        result[note_on_mask] = shifted_on

    return result


def time_stretch_tokens(
    tokens: np.ndarray,
    scale: float,
    tokenizer: PianoTokenizer,
) -> np.ndarray:
    """Scale DURATION and TIME_SHIFT tokens by ``scale``, leaving all other events untouched.

    Consecutive ``TIME_SHIFT`` tokens are merged before scaling and re-emitted in canonical
    greedy chunks so inter-event timing stays accurate. Callers needing a fixed window length
    should truncate or pad the returned array.
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be > 0, got {scale}")

    result = np.array(tokens, dtype=np.int64, copy=True)
    if scale == 1.0 or result.size == 0:
        return result

    dur_offset = tokenizer.duration_offset
    vel_offset = tokenizer.velocity_offset
    dur_mask = (result >= dur_offset) & (result < vel_offset)
    if np.any(dur_mask):
        dur_lut = np.array(
            [
                dur_offset + tokenizer.duration_ms_to_bin(ms * scale)
                for ms in tokenizer.duration_bins_ms
            ],
            dtype=np.int64,
        )
        result[dur_mask] = dur_lut[result[dur_mask] - dur_offset]

    ts_offset = tokenizer.time_shift_offset
    pedal_off = tokenizer.pedal_off_id
    max_steps = tokenizer.config.num_time_shifts
    ts_mask = (result >= ts_offset) & (result < pedal_off)
    if not np.any(ts_mask):
        return result

    has_consecutive_ts = bool(np.any(ts_mask[:-1] & ts_mask[1:]))
    max_ts_steps = int(result[ts_mask].max() - ts_offset + 1)
    if not has_consecutive_ts and round(max_ts_steps * scale) <= max_steps:
        ts_lut = np.array(
            [ts_offset + max(1, round(step * scale)) - 1 for step in range(1, max_steps + 1)],
            dtype=np.int64,
        )
        result[ts_mask] = ts_lut[result[ts_mask] - ts_offset]
        return result

    out: list[int] = []
    n = int(result.size)
    idx = 0
    while idx < n:
        if ts_mask[idx]:
            total_steps = 0
            while idx < n and ts_mask[idx]:
                total_steps += int(result[idx] - ts_offset) + 1
                idx += 1
            remaining = max(1, round(total_steps * scale))
            while remaining > 0:
                chunk = min(remaining, max_steps)
                out.append(ts_offset + chunk - 1)
                remaining -= chunk
        else:
            out.append(int(result[idx]))
            idx += 1
    return np.asarray(out, dtype=np.int64)


def inject_countdown_tokens(
    music_slice: np.ndarray,
    tokenizer: PianoTokenizer,
) -> np.ndarray:
    """Insert inline COUNTDOWN_30S/15S/5S cues into an EOS-terminated token slice.

    Computes exact remaining musical milliseconds before EOS from ``TIME_SHIFT`` tokens
    and inserts each countdown cue once at the earliest onset crossing ``<= 30s / 15s / 5s``
    remaining (skipping any threshold larger than the slice's total duration).
    """
    if not tokenizer.has_countdown_tokens or music_slice.size == 0:
        return music_slice
    if int(music_slice[-1]) != tokenizer.eos_id:
        return music_slice

    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    step_ms = tokenizer.config.time_step_ms
    schedule = tokenizer.countdown_schedule_ms

    ts_mask = (music_slice >= ts_start) & (music_slice < ts_end)
    if not np.any(ts_mask):
        return music_slice

    total_ms = int(np.sum((music_slice[ts_mask] - ts_start + 1) * step_ms))
    next_idx = 0
    while next_idx < len(schedule) and total_ms < schedule[next_idx][1]:
        next_idx += 1
    if next_idx >= len(schedule):
        return music_slice

    out: list[int] = []
    remaining_ms = total_ms
    start_pos = 0
    if int(music_slice[0]) == tokenizer.bos_id:
        out.append(int(music_slice[0]))
        start_pos = 1

    while next_idx < len(schedule) and remaining_ms <= schedule[next_idx][1]:
        out.append(schedule[next_idx][0])
        next_idx += 1

    for tok in music_slice[start_pos:]:
        tok_int = int(tok)
        out.append(tok_int)
        if ts_start <= tok_int < ts_end:
            remaining_ms -= (tok_int - ts_start + 1) * step_ms
            while next_idx < len(schedule) and remaining_ms <= schedule[next_idx][1]:
                out.append(schedule[next_idx][0])
                next_idx += 1

    return np.asarray(out, dtype=np.int64)


def inject_elapsed_tokens(
    music_slice: np.ndarray,
    tokenizer: PianoTokenizer,
    *,
    initial_elapsed_ms: float = 0.0,
) -> np.ndarray:
    """Insert inline forward ELAPSED_30S..ELAPSED_600S clock cues into a token slice.

    Tracks cumulative musical milliseconds from ``initial_elapsed_ms`` using ``TIME_SHIFT``
    tokens and emits each 30s clock mark once immediately after the first ``TIME_SHIFT``
    that reaches or crosses its threshold.
    """
    if not tokenizer.has_elapsed_tokens or music_slice.size == 0:
        return music_slice

    schedule = tokenizer.elapsed_schedule_ms
    next_idx = 0
    while next_idx < len(schedule) and initial_elapsed_ms >= schedule[next_idx][1]:
        next_idx += 1
    if next_idx >= len(schedule):
        return music_slice

    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    step_ms = tokenizer.config.time_step_ms

    ts_mask = (music_slice >= ts_start) & (music_slice < ts_end)
    if not np.any(ts_mask):
        return music_slice
    slice_ms = int(np.sum((music_slice[ts_mask].astype(np.int64) - ts_start + 1) * step_ms))
    if initial_elapsed_ms + slice_ms < schedule[next_idx][1]:
        return music_slice

    out: list[int] = []
    elapsed_ms = float(initial_elapsed_ms)
    for tok in music_slice:
        tok_int = int(tok)
        out.append(tok_int)
        if ts_start <= tok_int < ts_end:
            elapsed_ms += (tok_int - ts_start + 1) * step_ms
            while next_idx < len(schedule) and elapsed_ms >= schedule[next_idx][1]:
                out.append(schedule[next_idx][0])
                next_idx += 1

    return np.asarray(out, dtype=np.int64)


class PianoSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped PyTorch causal LM dataset over v2 tokenized piano sequences.

    When ``use_section_tokens=True`` (default), each item returns ``(input_ids, target_ids)``
    of shape ``(context_length,)`` with a 2-token conditioning prefix
    ``[STYLE_TOKEN, SECTION_TOKEN, *music_slice]`` (with ``target_ids[0] = PAD_TOKEN_ID`` so
    loss is evaluated purely on music tokens). When ``use_countdown_tokens=True``, EOS-ending
    windows additionally receive inline ``COUNTDOWN_30S/15S/5S`` cues whose target positions
    are masked to ``PAD_TOKEN_ID`` so the model never predicts conductor cues. When
    ``use_section_tokens=False``, falls back to the legacy 1-token ``[STYLE_TOKEN, *music_slice]``
    layout.

    All stochastic augmentations (pitch transposition, time-stretch, style/section/countdown
    dropout, random-offset cropping, and EOS tail oversampling) are strictly disabled on
    ``"validation"`` and ``"test"`` splits (and whenever ``augment=False``).
    """

    def __init__(
        self,
        token_dir: str | Path,
        split: str,
        context_length: int,
        stride: int | None = None,
        pitch_shift_range: int = 0,
        time_stretch_range: float = 0.0,
        style_dropout_prob: float = 0.15,
        section_dropout_prob: float = 0.15,
        countdown_dropout_prob: float = 0.15,
        length_dropout_prob: float = 0.15,
        elapsed_dropout_prob: float = 0.10,
        seed: int | None = None,
        random_crop: bool = False,
        bos_sample_prob: float = 0.0,
        eos_sample_prob: float = 0.15,
        piece_sampling: str = "chunk",
        max_piece_tokens: int | None = None,
        use_section_tokens: bool = True,
        use_countdown_tokens: bool | None = None,
        use_length_tokens: bool = False,
        use_elapsed_tokens: bool = False,
        augment: bool | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
        resolved_use_countdown = (
            bool(use_section_tokens) if use_countdown_tokens is None else bool(use_countdown_tokens)
        )
        if resolved_use_countdown and not use_section_tokens:
            raise ValueError("use_countdown_tokens=True requires use_section_tokens=True")
        if piece_sampling not in ("chunk", "balanced"):
            raise ValueError(
                f"piece_sampling must be 'chunk' or 'balanced', got '{piece_sampling}'"
            )
        prefix_len = 1 + int(bool(use_section_tokens)) + int(bool(use_length_tokens))
        if context_length < prefix_len:
            raise ValueError(f"context_length must be >= {prefix_len}, got {context_length}")
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if pitch_shift_range < 0:
            raise ValueError(f"pitch_shift_range must be >= 0, got {pitch_shift_range}")
        if not (0.0 <= time_stretch_range < 0.5):
            raise ValueError(f"time_stretch_range must be in [0.0, 0.5), got {time_stretch_range}")
        if not (0.0 <= style_dropout_prob <= 1.0):
            raise ValueError(f"style_dropout_prob must be in [0.0, 1.0], got {style_dropout_prob}")
        if not (0.0 <= section_dropout_prob <= 1.0):
            raise ValueError(
                f"section_dropout_prob must be in [0.0, 1.0], got {section_dropout_prob}"
            )
        if not (0.0 <= countdown_dropout_prob <= 1.0):
            raise ValueError(
                f"countdown_dropout_prob must be in [0.0, 1.0], got {countdown_dropout_prob}"
            )
        if not (0.0 <= length_dropout_prob <= 1.0):
            raise ValueError(
                f"length_dropout_prob must be in [0.0, 1.0], got {length_dropout_prob}"
            )
        if not (0.0 <= elapsed_dropout_prob <= 1.0):
            raise ValueError(
                f"elapsed_dropout_prob must be in [0.0, 1.0], got {elapsed_dropout_prob}"
            )
        if not (0.0 <= bos_sample_prob <= 1.0):
            raise ValueError(f"bos_sample_prob must be in [0.0, 1.0], got {bos_sample_prob}")
        if not (0.0 <= eos_sample_prob <= 1.0):
            raise ValueError(f"eos_sample_prob must be in [0.0, 1.0], got {eos_sample_prob}")
        if bos_sample_prob + eos_sample_prob > 1.0:
            raise ValueError(
                f"bos_sample_prob ({bos_sample_prob}) + eos_sample_prob ({eos_sample_prob}) "
                "must be <= 1.0"
            )
        if max_piece_tokens is not None and max_piece_tokens < 1:
            raise ValueError(
                f"max_piece_tokens must be >= 1 when set, got {max_piece_tokens}"
            )

        self.token_dir = Path(token_dir)
        self.split = split
        self.context_length = context_length
        self.use_section_tokens = bool(use_section_tokens)
        self.use_countdown_tokens = resolved_use_countdown
        self.use_length_tokens = bool(use_length_tokens)
        self.use_elapsed_tokens = bool(use_elapsed_tokens)
        self._prefix_len = prefix_len
        self._max_music_len = context_length - (prefix_len - 1)
        self.stride = self._max_music_len if stride is None else stride
        self.max_piece_tokens = max_piece_tokens

        is_train = split == "train"
        self.augment = bool(is_train if augment is None else (augment and is_train))
        # Never apply train-time augmentations, balanced resampling, or random cropping
        # to validation or test splits.
        self.pitch_shift_range = pitch_shift_range if self.augment else 0
        self.time_stretch_range = float(time_stretch_range) if self.augment else 0.0
        self.style_dropout_prob = float(style_dropout_prob) if self.augment else 0.0
        self.section_dropout_prob = (
            float(section_dropout_prob) if (self.augment and self.use_section_tokens) else 0.0
        )
        self.countdown_dropout_prob = (
            float(countdown_dropout_prob) if (self.augment and self.use_countdown_tokens) else 0.0
        )
        self.length_dropout_prob = (
            float(length_dropout_prob) if (self.augment and self.use_length_tokens) else 0.0
        )
        self.elapsed_dropout_prob = (
            float(elapsed_dropout_prob) if (self.augment and self.use_elapsed_tokens) else 0.0
        )
        self.piece_sampling = piece_sampling if self.augment else "chunk"
        self.random_crop = bool(random_crop) if self.augment else False
        self.bos_sample_prob = (
            float(bos_sample_prob) if (self.augment and self.random_crop) else 0.0
        )
        self.eos_sample_prob = (
            float(eos_sample_prob) if (self.augment and self.random_crop) else 0.0
        )

        self.shard = load_token_shard(self.token_dir, split)
        self.metadata = self.shard.metadata
        self.split_stats = self.metadata.splits[split]
        self.tokenizer_config = replace(
            self.shard.tokenizer_config,
            include_section_tokens=self.use_section_tokens,
            include_countdown_tokens=self.use_countdown_tokens,
            include_length_tokens=self.use_length_tokens,
            include_elapsed_tokens=self.use_elapsed_tokens,
        )
        self.tokenizer = PianoTokenizer(self.tokenizer_config)
        self.vocab_size = self.tokenizer.vocab_size

        self._rng: torch.Generator | None = None
        if seed is not None:
            self._rng = torch.Generator()
            self._rng.manual_seed(seed)

        self._piece_durations_ms: np.ndarray | None = (
            self._compute_piece_durations_ms() if self.use_length_tokens else None
        )
        self._included_sequences = 0
        self._chunk_index = self._build_chunk_index()

    def _compute_piece_durations_ms(self) -> np.ndarray:
        offsets = self.shard.offsets
        num_sequences = len(offsets) - 1
        ts_start = self.tokenizer.time_shift_offset
        ts_end = self.tokenizer.pedal_off_id
        step_ms = self.tokenizer.config.time_step_ms
        durations = np.zeros(num_sequences, dtype=np.int64)
        for seq_idx in range(num_sequences):
            seq = self.shard.tokens[int(offsets[seq_idx]) : int(offsets[seq_idx + 1])]
            ts_mask = (seq >= ts_start) & (seq < ts_end)
            if np.any(ts_mask):
                durations[seq_idx] = int(
                    np.sum((seq[ts_mask].astype(np.int64) - ts_start + 1) * step_ms)
                )
        return durations

    def _build_chunk_index(self) -> np.ndarray:
        chunks: list[tuple[int, int]] = []
        offsets = self.shard.offsets
        num_sequences = len(offsets) - 1
        included = 0
        for seq_idx in range(num_sequences):
            seq_len = int(offsets[seq_idx + 1] - offsets[seq_idx])
            if self.max_piece_tokens is not None and seq_len > self.max_piece_tokens:
                continue
            included += 1
            if self.piece_sampling == "balanced":
                if seq_len <= self._max_music_len:
                    chunks.append((seq_idx, 0))
                else:
                    raw_chunks = max(1, math.ceil(seq_len / self._max_music_len))
                    num_slots = max(1, round(math.sqrt(raw_chunks)))
                    max_start = seq_len - self._max_music_len
                    if num_slots == 1:
                        chunks.append((seq_idx, 0))
                    else:
                        for slot in range(num_slots):
                            pos = round(slot * max_start / (num_slots - 1))
                            chunks.append((seq_idx, pos))
                continue

            start = 0
            while start < seq_len:
                chunks.append((seq_idx, start))
                if start + self._max_music_len >= seq_len:
                    break
                start += self.stride
        self._included_sequences = included
        if not chunks:
            return np.empty((0, 2), dtype=np.int64)
        return np.asarray(chunks, dtype=np.int64)

    @property
    def num_sequences(self) -> int:
        return self._included_sequences

    @property
    def total_tokens(self) -> int:
        return len(self.shard.tokens)

    def __len__(self) -> int:
        return len(self._chunk_index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_idx = int(self._chunk_index[idx, 0])
        start = int(self._chunk_index[idx, 1])

        seq_start = int(self.shard.offsets[seq_idx])
        seq_end = int(self.shard.offsets[seq_idx + 1])
        seq_len = seq_end - seq_start
        max_music_len = self._max_music_len

        eos_anchored = False
        if self.random_crop:
            if seq_len <= max_music_len:
                # Always keep pieces that fit completely inside the window intact from BOS to EOS.
                start = 0
            else:
                u = (
                    float(torch.rand((1,), generator=self._rng).item())
                    if (self.bos_sample_prob > 0.0 or self.eos_sample_prob > 0.0)
                    else 1.0
                )
                if u < self.bos_sample_prob:
                    start = 0
                elif u < self.bos_sample_prob + self.eos_sample_prob:
                    eos_anchored = True
                    max_tail = min(seq_len, max_music_len)
                    min_tail = min(max_tail, max(64, max_music_len // 4))
                    tail_len = (
                        int(
                            torch.randint(min_tail, max_tail + 1, (1,), generator=self._rng).item()
                        )
                        if min_tail < max_tail
                        else max_tail
                    )
                    start = seq_len - tail_len
                else:
                    max_start = seq_len - max_music_len
                    start = int(
                        torch.randint(0, max_start + 1, (1,), generator=self._rng).item()
                    )

        window_start = seq_start + start
        window_end = min(window_start + max_music_len, seq_end)
        rel_end = window_end - seq_start
        music_slice = np.array(
            self.shard.tokens[window_start:window_end],
            dtype=np.int64,
            copy=True,
        )

        if self.pitch_shift_range > 0:
            low_shift, high_shift = valid_pitch_shift_bounds(
                music_slice, self.pitch_shift_range, self.tokenizer
            )
            if low_shift < high_shift:
                shift = int(
                    torch.randint(low_shift, high_shift + 1, (1,), generator=self._rng).item()
                )
                if shift != 0:
                    music_slice = transpose_tokens(music_slice, shift, self.tokenizer)

        time_scale = 1.0
        if self.time_stretch_range > 0.0:
            u_scale = float(torch.rand((1,), generator=self._rng).item())
            time_scale = (1.0 - self.time_stretch_range) + (2.0 * self.time_stretch_range * u_scale)
            music_slice = time_stretch_tokens(music_slice, time_scale, self.tokenizer)
            if music_slice.size > max_music_len:
                if eos_anchored or (rel_end >= seq_len and start > 0):
                    # Preserve EOS at the tail when time-stretch expands an ending slice.
                    music_slice = music_slice[-max_music_len:]
                else:
                    music_slice = music_slice[:max_music_len]

        if self.use_countdown_tokens and rel_end >= seq_len:
            inject_cd = True
            if self.countdown_dropout_prob > 0.0:
                u_cd = float(torch.rand((1,), generator=self._rng).item())
                if u_cd < self.countdown_dropout_prob:
                    inject_cd = False
            if inject_cd:
                music_slice = inject_countdown_tokens(music_slice, self.tokenizer)
                if music_slice.size > max_music_len:
                    music_slice = music_slice[-max_music_len:]

        if self.use_elapsed_tokens:
            inject_el = True
            if self.elapsed_dropout_prob > 0.0:
                u_el = float(torch.rand((1,), generator=self._rng).item())
                if u_el < self.elapsed_dropout_prob:
                    inject_el = False
            if inject_el:
                initial_elapsed_ms = 0.0
                if start > 0:
                    prefix_seq = self.shard.tokens[seq_start:window_start]
                    ts_start = self.tokenizer.time_shift_offset
                    ts_end = self.tokenizer.pedal_off_id
                    ts_mask = (prefix_seq >= ts_start) & (prefix_seq < ts_end)
                    if np.any(ts_mask):
                        raw_prefix_ms = int(
                            np.sum(
                                (prefix_seq[ts_mask].astype(np.int64) - ts_start + 1)
                                * self.tokenizer.config.time_step_ms
                            )
                        )
                        initial_elapsed_ms = float(raw_prefix_ms) * time_scale
                music_slice = inject_elapsed_tokens(
                    music_slice, self.tokenizer, initial_elapsed_ms=initial_elapsed_ms
                )
                if music_slice.size > max_music_len:
                    if eos_anchored or (rel_end >= seq_len and start > 0):
                        music_slice = music_slice[-max_music_len:]
                    else:
                        music_slice = music_slice[:max_music_len]

        style_token = int(self.shard.styles[seq_idx])
        if self.style_dropout_prob > 0.0:
            u_style = float(torch.rand((1,), generator=self._rng).item())
            if u_style < self.style_dropout_prob:
                style_token = self.tokenizer.style_uncond_id

        prefix_tokens: list[int] = [style_token]
        if self.use_section_tokens:
            section_token = self.tokenizer.section_token_for_window(
                start, rel_end, seq_len, eos_anchored=eos_anchored
            )
            if self.section_dropout_prob > 0.0:
                u_sec = float(torch.rand((1,), generator=self._rng).item())
                if u_sec < self.section_dropout_prob:
                    assert self.tokenizer.section_unspec_id is not None
                    section_token = self.tokenizer.section_unspec_id
            prefix_tokens.append(section_token)

        if self.use_length_tokens:
            assert self._piece_durations_ms is not None
            scaled_duration_ms = float(self._piece_durations_ms[seq_idx]) * time_scale
            length_token = self.tokenizer.duration_ms_to_length_token(scaled_duration_ms)
            if self.length_dropout_prob > 0.0:
                u_len = float(torch.rand((1,), generator=self._rng).item())
                if u_len < self.length_dropout_prob:
                    assert self.tokenizer.length_unspec_id is not None
                    length_token = self.tokenizer.length_unspec_id
            prefix_tokens.append(length_token)

        valid_len = int(music_slice.size)
        prefix_len = len(prefix_tokens)
        input_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)
        target_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)

        window = np.empty(valid_len + prefix_len, dtype=np.int64)
        for idx_p, tok_p in enumerate(prefix_tokens):
            window[idx_p] = tok_p
        window[prefix_len:] = music_slice

        span = valid_len + prefix_len - 1
        input_ids[:span] = torch.from_numpy(window[:-1])
        target_ids[:span] = torch.from_numpy(window[1:])
        # Never penalize predicting conditioning prefix tokens; compute loss strictly on music.
        if prefix_len > 1:
            target_ids[: prefix_len - 1] = self.tokenizer.pad_id
        if self.use_countdown_tokens:
            cd_start = self.tokenizer.countdown_offset
            cd_end = cd_start + self.tokenizer.config.num_countdowns
            target_ids[(target_ids >= cd_start) & (target_ids < cd_end)] = self.tokenizer.pad_id
        if self.use_elapsed_tokens:
            el_start = self.tokenizer.elapsed_offset
            el_end = el_start + self.tokenizer.config.num_elapsed
            target_ids[(target_ids >= el_start) & (target_ids < el_end)] = self.tokenizer.pad_id

        return input_ids, target_ids

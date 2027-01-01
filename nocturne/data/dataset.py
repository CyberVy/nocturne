"""Compact uint16 v3 token shard storage and PyTorch causal sequence Dataset."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from nocturne.data.maestro import VALID_SPLITS
from nocturne.metrics import extract_profile_labels_from_tokens
from nocturne.tokenizer import (
    PAD_TOKEN_ID,
    PROFILE_GROUP_ORDER,
    PianoTokenizer,
    TokenizerConfig,
)

SHARD_FORMAT_VERSION = "v3"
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
    """Loaded memory-mapped v3 token shard for a single dataset split."""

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
            has_prefix = (arr >= tokenizer.style_offset) & (arr < tokenizer.note_on_offset)
            if tokenizer.has_length_tokens:
                has_prefix |= (arr >= tokenizer.length_offset) & (
                    arr < tokenizer.length_offset + tokenizer.config.num_lengths
                )
            if tokenizer.has_profile_tokens:
                has_prefix |= (arr >= tokenizer.profile_offset) & (
                    arr < tokenizer.profile_offset + tokenizer.config.num_profile_tokens
                )
            if bool(has_prefix.any()):
                bad_idx = int(np.flatnonzero(has_prefix)[0])
                bad_tok = int(arr[bad_idx])
                raise ValueError(
                    f"Sequence {seq_idx} contains prefix control token "
                    f"{tokenizer.token_to_name(bad_tok)} ({bad_tok}) at index {bad_idx}; "
                    "shard sequences must not include style/length/profile prefixes"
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
    """Load and validate a v3 memory-mapped token shard for ``split``."""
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
    ts_bins_ms = tokenizer.time_shift_bins_ms
    max_shift_ms = ts_bins_ms[-1]
    max_ts_token_id = ts_offset + len(ts_bins_ms) - 1
    split_threshold_ms = max_shift_ms + ts_bins_ms[0] / 2.0
    ts_mask = (result >= ts_offset) & (result < pedal_off)
    if not np.any(ts_mask):
        return result

    has_consecutive_ts = bool(np.any(ts_mask[:-1] & ts_mask[1:]))
    max_single_ms = ts_bins_ms[int(result[ts_mask].max()) - ts_offset]
    if not has_consecutive_ts and (max_single_ms * scale) < split_threshold_ms:
        ts_lut = np.array(
            [ts_offset + tokenizer.time_shift_ms_to_bin(ms * scale) for ms in ts_bins_ms],
            dtype=np.int64,
        )
        result[ts_mask] = ts_lut[result[ts_mask] - ts_offset]
        return result

    out: list[int] = []
    n = int(result.size)
    idx = 0
    while idx < n:
        if ts_mask[idx]:
            total_ms = 0
            while idx < n and ts_mask[idx]:
                total_ms += ts_bins_ms[int(result[idx]) - ts_offset]
                idx += 1
            remaining_ms = total_ms * scale
            while remaining_ms >= split_threshold_ms:
                out.append(max_ts_token_id)
                remaining_ms -= max_shift_ms
            out.append(ts_offset + tokenizer.time_shift_ms_to_bin(remaining_ms))
        else:
            out.append(int(result[idx]))
            idx += 1
    return np.asarray(out, dtype=np.int64)


class PianoSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped PyTorch causal LM dataset over v3 tokenized piano sequences.

    Each item returns ``(input_ids, target_ids)`` of shape ``(context_length,)`` with a
    conditioning prefix ``[STYLE_TOKEN, (LENGTH_TOKEN,), (*PROFILE_TOKENS)]`` (defaulting to
    ``use_length_tokens=True, use_profile_tokens=False``). When ``use_profile_tokens=True``,
    the 6 musical profile tokens (PACE, TEXTURE, VOICING, DYNAMICS, HARMONY, ENERGY) are
    computed online after pitch-shift and time-stretch augmentations without altering on-disk
    v3 shards. Prefix target positions ``target_ids[:prefix_len - 1]`` are masked to
    ``PAD_TOKEN_ID`` so loss is evaluated strictly on music tokens.

    All stochastic augmentations (pitch transposition, time-stretch, style/length/profile
    dropout, random-offset cropping, EOS tail oversampling, piece balancing, and
    composer-balanced sampling) are strictly disabled on ``"validation"`` and ``"test"`` splits
    (and whenever ``augment=False``).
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
        length_dropout_prob: float = 0.15,
        profile_dropout_prob: float = 0.25,
        all_profile_dropout_prob: float = 0.10,
        seed: int | None = None,
        random_crop: bool = False,
        bos_sample_prob: float = 0.0,
        eos_sample_prob: float = 0.15,
        piece_sampling: str = "chunk",
        composer_sampling: str = "natural",
        max_uncond_style_share: float = 0.25,
        max_piece_tokens: int | None = None,
        use_length_tokens: bool = True,
        use_profile_tokens: bool = False,
        pad_to_context_length: bool = True,
        augment: bool | None = None,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
        if piece_sampling not in ("chunk", "balanced"):
            raise ValueError(
                f"piece_sampling must be 'chunk' or 'balanced', got '{piece_sampling}'"
            )
        if composer_sampling not in ("natural", "balanced"):
            raise ValueError(
                f"composer_sampling must be 'natural' or 'balanced', got '{composer_sampling}'"
            )
        if not (0.0 < max_uncond_style_share <= 1.0):
            raise ValueError(
                f"max_uncond_style_share must be in (0.0, 1.0], got {max_uncond_style_share}"
            )
        if use_profile_tokens and not use_length_tokens:
            raise ValueError("use_profile_tokens=True requires use_length_tokens=True")
        prefix_len = (
            1
            + int(bool(use_length_tokens))
            + (len(PROFILE_GROUP_ORDER) if use_profile_tokens else 0)
        )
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
        if not (0.0 <= length_dropout_prob <= 1.0):
            raise ValueError(
                f"length_dropout_prob must be in [0.0, 1.0], got {length_dropout_prob}"
            )
        if not (0.0 <= profile_dropout_prob <= 1.0):
            raise ValueError(
                f"profile_dropout_prob must be in [0.0, 1.0], got {profile_dropout_prob}"
            )
        if not (0.0 <= all_profile_dropout_prob <= 1.0):
            raise ValueError(
                f"all_profile_dropout_prob must be in [0.0, 1.0], got {all_profile_dropout_prob}"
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
        self.use_length_tokens = bool(use_length_tokens)
        self.use_profile_tokens = bool(use_profile_tokens)
        self.pad_to_context_length = bool(pad_to_context_length)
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
        self.length_dropout_prob = (
            float(length_dropout_prob) if (self.augment and self.use_length_tokens) else 0.0
        )
        self.profile_dropout_prob = (
            float(profile_dropout_prob) if (self.augment and self.use_profile_tokens) else 0.0
        )
        self.all_profile_dropout_prob = (
            float(all_profile_dropout_prob) if (self.augment and self.use_profile_tokens) else 0.0
        )
        self.piece_sampling = piece_sampling if self.augment else "chunk"
        self.composer_sampling = composer_sampling if self.augment else "natural"
        self.max_uncond_style_share = float(max_uncond_style_share)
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
            include_length_tokens=self.use_length_tokens,
            include_profile_tokens=self.use_profile_tokens,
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
        if num_sequences == 0:
            return np.empty(0, dtype=np.int64)

        lengths = offsets[1:] - offsets[:-1]
        non_empty = lengths > 0
        durations = np.zeros(num_sequences, dtype=np.int64)
        if not np.any(non_empty):
            return durations

        ts_bins = self.tokenizer.time_shift_bins_ms
        ts_start = self.tokenizer.time_shift_offset
        lut_size = max(self.tokenizer.vocab_size, self.metadata.vocab_size)
        lut_dtype = np.uint16 if max(ts_bins) <= UINT16_MAX else np.int64
        ts_lut = np.zeros(lut_size, dtype=lut_dtype)
        ts_lut[ts_start : ts_start + len(ts_bins)] = ts_bins

        token_ms = ts_lut[self.shard.tokens]
        durations[non_empty] = np.add.reduceat(
            token_ms,
            offsets[:-1][non_empty],
            dtype=np.int64,
        )
        return durations

    def _balance_chunk_index_by_composer(self, chunks: np.ndarray) -> np.ndarray:
        """Equalize present named composers while keeping all STYLE_UNCOND chunks bounded.

        Deterministic across all DDP ranks and preserves every real chunk (never drops data).
        """
        if chunks.size == 0:
            return chunks

        uncond_rows: list[int] = []
        named_groups: dict[int, list[int]] = {}
        styles = self.shard.styles
        for row_idx in range(len(chunks)):
            style_id = int(styles[int(chunks[row_idx, 0])])
            if self.tokenizer.is_named_composer_token(style_id):
                named_groups.setdefault(style_id, []).append(row_idx)
            else:
                uncond_rows.append(row_idx)

        num_present_named = len(named_groups)
        if num_present_named == 0:
            return chunks

        max_named_chunks = max(len(rows) for rows in named_groups.values())
        target_per_named = max_named_chunks
        uncond_count = len(uncond_rows)
        if uncond_count > 0 and self.max_uncond_style_share < 1.0:
            min_for_uncond_cap = math.ceil(
                uncond_count
                * (1.0 - self.max_uncond_style_share)
                / (self.max_uncond_style_share * num_present_named)
            )
            target_per_named = max(target_per_named, min_for_uncond_cap)

        balanced_rows: list[int] = list(uncond_rows)
        for style_id in sorted(named_groups):
            rows = named_groups[style_id]
            full_repeats, remainder = divmod(target_per_named, len(rows))
            balanced_rows.extend(rows * full_repeats)
            if remainder > 0:
                step = len(rows) / float(remainder)
                balanced_rows.extend(rows[int(i * step)] for i in range(remainder))

        return chunks[np.asarray(balanced_rows, dtype=np.int64)]

    def _build_chunk_index(self) -> np.ndarray:
        chunks: list[tuple[int, int]] = []
        offsets = self.shard.offsets
        num_sequences = len(offsets) - 1
        included = 0
        for seq_idx in range(num_sequences):
            seq_len = int(offsets[seq_idx + 1] - offsets[seq_idx])
            if seq_len == 0:
                continue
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
        chunk_arr = np.asarray(chunks, dtype=np.int64)
        if self.composer_sampling == "balanced":
            chunk_arr = self._balance_chunk_index_by_composer(chunk_arr)
        return chunk_arr

    @property
    def num_sequences(self) -> int:
        return self._included_sequences

    @property
    def total_tokens(self) -> int:
        return len(self.shard.tokens)

    @property
    def chunk_lengths(self) -> np.ndarray:
        """Return the nominal unpadded (input/target) span of every indexed chunk."""
        if len(self._chunk_index) == 0:
            return np.empty(0, dtype=np.int64)
        seq_indices = self._chunk_index[:, 0]
        starts = self._chunk_index[:, 1]
        seq_lens = self.shard.offsets[seq_indices + 1] - self.shard.offsets[seq_indices]
        if self.random_crop:
            valid_lens = np.minimum(seq_lens, self._max_music_len)
        else:
            valid_lens = np.minimum(seq_lens - starts, self._max_music_len)
        return np.maximum(valid_lens + (self._prefix_len - 1), 0)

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
        truncated_by_stretch = False
        if self.time_stretch_range > 0.0:
            u_scale = float(torch.rand((1,), generator=self._rng).item())
            time_scale = (1.0 - self.time_stretch_range) + (2.0 * self.time_stretch_range * u_scale)
            music_slice = time_stretch_tokens(music_slice, time_scale, self.tokenizer)
            if music_slice.size > max_music_len:
                truncated_by_stretch = True
                if eos_anchored or (rel_end >= seq_len and start > 0):
                    # Preserve EOS at the tail when time-stretch expands an ending slice.
                    music_slice = music_slice[-max_music_len:]
                else:
                    music_slice = music_slice[:max_music_len]

        style_token = int(self.shard.styles[seq_idx])
        if self.style_dropout_prob > 0.0:
            u_style = float(torch.rand((1,), generator=self._rng).item())
            if u_style < self.style_dropout_prob:
                style_token = self.tokenizer.style_uncond_id

        prefix_tokens: list[int] = [style_token]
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

        if self.use_profile_tokens:
            drop_all_profiles = (
                self.all_profile_dropout_prob > 0.0
                and float(torch.rand((1,), generator=self._rng).item())
                < self.all_profile_dropout_prob
            )
            if drop_all_profiles:
                profile_tokens = list(self.tokenizer.profile_unspec_tokens())
            else:
                is_complete_piece = (
                    start == 0 and window_end == seq_end and not truncated_by_stretch
                )
                profile_labels = extract_profile_labels_from_tokens(
                    music_slice,
                    self.tokenizer,
                    is_complete_piece=is_complete_piece,
                )
                profile_tokens = list(self.tokenizer.profiles_to_tokens(profile_labels))
                if self.profile_dropout_prob > 0.0:
                    drop_draws = torch.rand(
                        (len(PROFILE_GROUP_ORDER),), generator=self._rng
                    )
                    for slot_idx, group in enumerate(PROFILE_GROUP_ORDER):
                        if float(drop_draws[slot_idx].item()) < self.profile_dropout_prob:
                            profile_tokens[slot_idx] = self.tokenizer.profile_unspec_ids[group]
            prefix_tokens.extend(profile_tokens)

        valid_len = int(music_slice.size)
        prefix_len = len(prefix_tokens)

        window = np.empty(valid_len + prefix_len, dtype=np.int64)
        for idx_p, tok_p in enumerate(prefix_tokens):
            window[idx_p] = tok_p
        window[prefix_len:] = music_slice

        span = valid_len + prefix_len - 1
        if self.pad_to_context_length:
            input_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)
            target_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)
            input_ids[:span] = torch.from_numpy(window[:-1])
            target_ids[:span] = torch.from_numpy(window[1:])
        else:
            # Clone both views so masking target_ids never mutates overlapping input_ids.
            input_ids = torch.from_numpy(window[:-1]).clone()
            target_ids = torch.from_numpy(window[1:]).clone()
        # Never penalize predicting conditioning prefix tokens; compute loss strictly on music.
        if prefix_len > 1:
            target_ids[: prefix_len - 1] = self.tokenizer.pad_id

        return input_ids, target_ids


@dataclass(frozen=True)
class LengthBucket:
    """Single length bucket pairing a padded sequence length with its batch size."""

    length: int
    batch_size: int

    def __post_init__(self) -> None:
        if self.length < 1:
            raise ValueError(f"Bucket length must be >= 1, got {self.length}")
        if self.batch_size < 1:
            raise ValueError(f"Bucket batch_size must be >= 1, got {self.batch_size}")


def parse_length_buckets(
    spec: str | Sequence[LengthBucket | tuple[int, int]],
) -> tuple[LengthBucket, ...]:
    """Parse and validate length buckets (e.g. ``'2048:4,4096:2,8192:1'``), sorted by length."""
    parsed: list[LengthBucket] = []
    if isinstance(spec, str):
        parts = [part.strip() for part in spec.split(",") if part.strip()]
        if not parts:
            raise ValueError("Length bucket spec must contain at least one 'length:batch_size'")
        for part in parts:
            fields = part.split(":")
            if len(fields) != 2:
                raise ValueError(
                    f"Invalid length bucket entry '{part}'; expected 'length:batch_size'"
                )
            try:
                length = int(fields[0].strip())
                batch_size = int(fields[1].strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer in length bucket entry '{part}'; expected 'length:batch_size'"
                ) from exc
            parsed.append(LengthBucket(length=length, batch_size=batch_size))
    else:
        for item in spec:
            if isinstance(item, LengthBucket):
                parsed.append(item)
            elif isinstance(item, tuple) and len(item) == 2:
                parsed.append(LengthBucket(length=int(item[0]), batch_size=int(item[1])))
            else:
                raise ValueError(
                    f"Invalid length bucket entry {item!r}; expected LengthBucket or (length, bs)"
                )
        if not parsed:
            raise ValueError("Length buckets must not be empty")

    seen_lengths: set[int] = set()
    for bucket in parsed:
        if bucket.length in seen_lengths:
            raise ValueError(f"Duplicate bucket length {bucket.length}")
        seen_lengths.add(bucket.length)

    return tuple(sorted(parsed, key=lambda bucket: bucket.length))


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Multi-length bucket batch sampler with intra-bucket and inter-bucket shuffling.

    Assigns every dataset chunk index to the smallest bucket that accommodates its nominal
    unpadded length, groups indices within each bucket using that bucket's ``batch_size``,
    and shuffles both intra-bucket item order and inter-bucket batch order every epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int] | np.ndarray,
        buckets: Sequence[LengthBucket | tuple[int, int]] | str,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        if num_replicas < 1:
            raise ValueError(f"num_replicas must be >= 1, got {num_replicas}")
        if not (0 <= rank < num_replicas):
            raise ValueError(f"rank must be in [0, {num_replicas}), got {rank}")

        self.buckets = parse_length_buckets(buckets)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self._epoch = 0

        lengths_arr = np.asarray(lengths, dtype=np.int64)
        if lengths_arr.ndim != 1:
            raise ValueError(f"lengths must be 1D, got shape {lengths_arr.shape}")
        if lengths_arr.size > 0:
            min_len = int(lengths_arr.min())
            max_len = int(lengths_arr.max())
            if min_len < 0:
                raise ValueError(f"lengths must be >= 0, got min={min_len}")
            max_bucket_len = self.buckets[-1].length
            if max_len > max_bucket_len:
                raise ValueError(
                    f"Max sequence length ({max_len}) exceeds largest bucket length "
                    f"({max_bucket_len})"
                )

        bucket_bounds = np.asarray([bucket.length for bucket in self.buckets], dtype=np.int64)
        assignments = (
            np.searchsorted(bucket_bounds, lengths_arr, side="left")
            if lengths_arr.size > 0
            else np.empty(0, dtype=np.int64)
        )
        self._bucket_indices: tuple[np.ndarray, ...] = tuple(
            np.flatnonzero(assignments == bucket_idx).astype(np.int64, copy=False)
            for bucket_idx in range(len(self.buckets))
        )

    def set_epoch(self, epoch: int) -> None:
        """Set epoch offset for deterministic intra- and inter-bucket shuffling."""
        self._epoch = int(epoch)

    def bucket_counts(self) -> dict[int, int]:
        """Return mapping of bucket length -> number of assigned dataset chunks."""
        return {
            bucket.length: int(indices.size)
            for bucket, indices in zip(self.buckets, self._bucket_indices, strict=True)
        }

    def _total_batches(self) -> int:
        total = 0
        for bucket, indices in zip(self.buckets, self._bucket_indices, strict=True):
            count = int(indices.size)
            if count == 0:
                continue
            if self.drop_last:
                total += count // bucket.batch_size
            else:
                total += math.ceil(count / bucket.batch_size)
        return total

    def __len__(self) -> int:
        total = self._total_batches()
        if self.num_replicas == 1:
            return total
        if self.drop_last:
            return total // self.num_replicas
        return math.ceil(total / self.num_replicas)

    def __iter__(self) -> Iterator[list[int]]:
        gen: torch.Generator | None = None
        if self.shuffle:
            gen = torch.Generator()
            gen.manual_seed(self.seed + self._epoch)

        per_bucket_batches: list[list[list[int]]] = []
        for bucket, indices in zip(self.buckets, self._bucket_indices, strict=True):
            count = int(indices.size)
            if count == 0:
                continue
            if gen is not None:
                perm = torch.randperm(count, generator=gen).numpy()
                ordered = indices[perm]
            else:
                ordered = indices

            bs = bucket.batch_size
            limit = (count // bs) * bs if self.drop_last else count
            bucket_batches = [ordered[start : start + bs].tolist() for start in range(0, limit, bs)]
            if bucket_batches:
                per_bucket_batches.append(bucket_batches)

        if not per_bucket_batches:
            return

        if self.num_replicas == 1:
            all_batches = [batch for group in per_bucket_batches for batch in group]
            if gen is not None and len(all_batches) > 1:
                batch_perm = torch.randperm(len(all_batches), generator=gen).tolist()
                all_batches = [all_batches[i] for i in batch_perm]
            yield from all_batches
            return

        # Group same-bucket batches across DDP ranks so ranks step through matching bucket lengths.
        world = self.num_replicas
        step_groups: list[list[list[int]]] = []
        leftovers: list[list[int]] = []
        all_batches: list[list[int]] = []
        for bucket_batches in per_bucket_batches:
            all_batches.extend(bucket_batches)
            full_limit = (len(bucket_batches) // world) * world
            for start in range(0, full_limit, world):
                step_groups.append(bucket_batches[start : start + world])
            leftovers.extend(bucket_batches[full_limit:])

        if leftovers:
            rem = len(leftovers) % world
            if rem != 0 and not self.drop_last:
                pad_needed = world - rem
                leftovers.extend(all_batches[i % len(all_batches)] for i in range(pad_needed))
            usable = (len(leftovers) // world) * world
            for start in range(0, usable, world):
                step_groups.append(leftovers[start : start + world])

        if gen is not None and len(step_groups) > 1:
            group_perm = torch.randperm(len(step_groups), generator=gen).tolist()
            step_groups = [step_groups[i] for i in group_perm]

        for step_group in step_groups:
            yield step_group[self.rank]


def _unpadded_sequence_length(input_ids: torch.Tensor, pad_id: int) -> int:
    """Return sequence length excluding trailing PAD tokens (O(1) for unpadded tensors)."""
    length = int(input_ids.size(0))
    if length == 0 or int(input_ids[-1].item()) != pad_id:
        return length
    non_pad = torch.nonzero(input_ids != pad_id, as_tuple=False)
    return int(non_pad[-1].item()) + 1 if non_pad.numel() > 0 else 0


class LengthBucketCollator:
    """Dynamic per-batch padding collator producing uniform ``[B, L_bucket]`` tensors.

    When ``buckets`` is provided, pads each batch to the smallest configured bucket length
    that fits the batch's longest sequence without exceeding the maximum bucket length
    eligible for ``B = len(batch)`` (preventing VRAM spikes if time-stretch expands a
    near-boundary sequence by a few tokens). When ``buckets`` is ``None``, pads directly to
    the longest unpadded sequence in the batch.
    """

    def __init__(
        self,
        buckets: Sequence[LengthBucket | tuple[int, int]] | str | None = None,
        *,
        pad_id: int = PAD_TOKEN_ID,
    ) -> None:
        self.buckets: tuple[LengthBucket, ...] | None = (
            parse_length_buckets(buckets) if buckets is not None else None
        )
        self.pad_id = int(pad_id)

    def __call__(
        self,
        batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not batch:
            raise ValueError("Cannot collate an empty batch")

        batch_size = len(batch)
        item_lengths: list[int] = []
        for idx, (inp, tgt) in enumerate(batch):
            if inp.ndim != 1 or tgt.ndim != 1 or inp.size(0) != tgt.size(0):
                raise ValueError(
                    f"Batch item {idx} must be matching 1D tensors, "
                    f"got input={tuple(inp.shape)}, target={tuple(tgt.shape)}"
                )
            item_lengths.append(_unpadded_sequence_length(inp, self.pad_id))

        max_item_len = max(item_lengths)
        if self.buckets is not None:
            eligible_lengths = [
                bucket.length for bucket in self.buckets if bucket.batch_size >= batch_size
            ]
            if not eligible_lengths:
                max_bs = max(bucket.batch_size for bucket in self.buckets)
                raise ValueError(
                    f"Batch size {batch_size} exceeds maximum configured bucket batch_size "
                    f"({max_bs})"
                )
            target_len = eligible_lengths[-1]
            for bucket_len in eligible_lengths:
                if bucket_len >= max_item_len:
                    target_len = bucket_len
                    break
        else:
            target_len = max_item_len

        dtype = batch[0][0].dtype
        batch_inputs = torch.full((batch_size, target_len), self.pad_id, dtype=dtype)
        batch_targets = torch.full((batch_size, target_len), self.pad_id, dtype=dtype)
        for row, ((inp, tgt), item_len) in enumerate(zip(batch, item_lengths, strict=True)):
            copy_len = min(item_len, target_len)
            if copy_len > 0:
                batch_inputs[row, :copy_len] = inp[:copy_len]
                batch_targets[row, :copy_len] = tgt[:copy_len]

        return batch_inputs, batch_targets

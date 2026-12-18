"""Compact uint16 token shard storage and PyTorch causal sequence Dataset."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from nocturne.data.maestro import VALID_SPLITS
from nocturne.tokenizer import PianoTokenizer, TokenizerConfig

SHARD_FORMAT_VERSION = "v1"
SHARD_METADATA_FILENAME = "metadata.json"
UINT16_MAX = int(np.iinfo(np.uint16).max)


@dataclass(frozen=True)
class SplitShardStats:
    """Index and summary metadata for a single tokenized dataset split."""

    split: str
    tokens_file: str
    offsets_file: str
    num_sequences: int
    total_tokens: int
    avg_sequence_length: float
    min_sequence_length: int
    max_sequence_length: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SplitShardStats:
        return cls(
            split=str(payload["split"]),
            tokens_file=str(payload["tokens_file"]),
            offsets_file=str(payload["offsets_file"]),
            num_sequences=int(payload["num_sequences"]),
            total_tokens=int(payload["total_tokens"]),
            avg_sequence_length=float(payload["avg_sequence_length"]),
            min_sequence_length=int(payload["min_sequence_length"]),
            max_sequence_length=int(payload["max_sequence_length"]),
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


def write_split_shard(
    output_dir: str | Path,
    split: str,
    sequences: Sequence[Sequence[int]],
    vocab_size: int,
) -> SplitShardStats:
    """Write a split's token sequences as compact uint16 tokens + int64 offsets shards."""
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
    if vocab_size < 1 or vocab_size > UINT16_MAX + 1:
        raise ValueError(f"vocab_size {vocab_size} does not fit in uint16")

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

    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    if lengths:
        np.cumsum(lengths, dtype=np.int64, out=offsets[1:])
        tokens = np.concatenate(arrays)
    else:
        tokens = np.empty(0, dtype=np.uint16)

    tokens_file = f"{split}.tokens.npy"
    offsets_file = f"{split}.offsets.npy"
    np.save(dest / tokens_file, tokens)
    np.save(dest / offsets_file, offsets)

    num_sequences = len(lengths)
    total_tokens = int(offsets[-1])
    avg_len = round(total_tokens / num_sequences, 2) if num_sequences > 0 else 0.0
    min_len = min(lengths) if lengths else 0
    max_len = max(lengths) if lengths else 0

    return SplitShardStats(
        split=split,
        tokens_file=tokens_file,
        offsets_file=offsets_file,
        num_sequences=num_sequences,
        total_tokens=total_tokens,
        avg_sequence_length=avg_len,
        min_sequence_length=min_len,
        max_sequence_length=max_len,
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


def valid_pitch_shift_bounds(
    tokens: np.ndarray,
    max_shift: int,
    tokenizer: PianoTokenizer,
) -> tuple[int, int]:
    """Return inclusive (min_shift, max_shift) keeping all note tokens inside piano range."""
    if max_shift <= 0 or tokens.size == 0:
        return (0, 0)

    note_on_mask = (tokens >= tokenizer.note_on_offset) & (tokens < tokenizer.note_off_offset)
    note_off_mask = (tokens >= tokenizer.note_off_offset) & (tokens < tokenizer.velocity_offset)

    pitch_indices: list[np.ndarray] = []
    if np.any(note_on_mask):
        pitch_indices.append(tokens[note_on_mask].astype(np.int64) - tokenizer.note_on_offset)
    if np.any(note_off_mask):
        pitch_indices.append(tokens[note_off_mask].astype(np.int64) - tokenizer.note_off_offset)

    if not pitch_indices:
        return (0, 0)

    all_pitches = np.concatenate(pitch_indices)
    min_pitch_idx = int(all_pitches.min())
    max_pitch_idx = int(all_pitches.max())

    low_shift = max(-max_shift, -min_pitch_idx)
    high_shift = min(max_shift, (tokenizer.config.num_pitches - 1) - max_pitch_idx)
    return (low_shift, high_shift)


def transpose_tokens(
    tokens: np.ndarray,
    semitones: int,
    tokenizer: PianoTokenizer,
) -> np.ndarray:
    """Shift NOTE_ON and NOTE_OFF token IDs by `semitones`, leaving all other events untouched."""
    result = np.array(tokens, dtype=np.int64, copy=True)
    if semitones == 0 or result.size == 0:
        return result

    note_on_mask = (result >= tokenizer.note_on_offset) & (result < tokenizer.note_off_offset)
    note_off_mask = (result >= tokenizer.note_off_offset) & (result < tokenizer.velocity_offset)

    if np.any(note_on_mask):
        shifted_on = result[note_on_mask] + semitones
        if np.any(
            (shifted_on < tokenizer.note_on_offset) | (shifted_on >= tokenizer.note_off_offset)
        ):
            raise ValueError(f"Pitch shift {semitones} moves NOTE_ON outside piano range")
        result[note_on_mask] = shifted_on

    if np.any(note_off_mask):
        shifted_off = result[note_off_mask] + semitones
        if np.any(
            (shifted_off < tokenizer.note_off_offset) | (shifted_off >= tokenizer.velocity_offset)
        ):
            raise ValueError(f"Pitch shift {semitones} moves NOTE_OFF outside piano range")
        result[note_off_mask] = shifted_off

    return result


class PianoSequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped PyTorch causal LM dataset over tokenized piano sequences.

    Each item returns `(input_ids, target_ids)` of shape `(context_length,)` where
    `target_ids` is the 1-token left shift of `input_ids`. Short or tail chunks are
    right-padded with `PAD_TOKEN_ID` (0) so trailing `EOS` is learned as a target and
    padded positions can be masked via `ignore_index=PAD_TOKEN_ID`.

    Pitch transposition augmentation and random-offset cropping are strictly restricted
    to the `"train"` split; on `"validation"` and `"test"` splits both are always disabled
    (`pitch_shift_range == 0`, `random_crop == False`, `bos_sample_prob == 0.0`).
    """

    def __init__(
        self,
        token_dir: str | Path,
        split: str,
        context_length: int,
        stride: int | None = None,
        pitch_shift_range: int = 0,
        seed: int | None = None,
        random_crop: bool = False,
        bos_sample_prob: float = 0.0,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split '{split}'; expected one of {VALID_SPLITS}")
        if context_length < 1:
            raise ValueError(f"context_length must be >= 1, got {context_length}")
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if pitch_shift_range < 0:
            raise ValueError(f"pitch_shift_range must be >= 0, got {pitch_shift_range}")
        if not (0.0 <= bos_sample_prob <= 1.0):
            raise ValueError(f"bos_sample_prob must be in [0.0, 1.0], got {bos_sample_prob}")

        self.token_dir = Path(token_dir)
        self.split = split
        self.context_length = context_length
        self.stride = context_length if stride is None else stride
        # Never apply train-time augmentation or random cropping to validation or test splits.
        self.pitch_shift_range = pitch_shift_range if split == "train" else 0
        self.random_crop = bool(random_crop) if split == "train" else False
        self.bos_sample_prob = (
            float(bos_sample_prob) if (split == "train" and self.random_crop) else 0.0
        )

        self.metadata = load_dataset_metadata(self.token_dir)
        if split not in self.metadata.splits:
            raise KeyError(f"Split '{split}' not found in {self.token_dir / SHARD_METADATA_FILENAME}")

        self.tokenizer = PianoTokenizer(self.metadata.tokenizer_config)
        if self.tokenizer.vocab_size != self.metadata.vocab_size:
            raise ValueError(
                f"Metadata vocab_size ({self.metadata.vocab_size}) does not match "
                f"tokenizer vocab_size ({self.tokenizer.vocab_size})"
            )

        self.split_stats = self.metadata.splits[split]
        tokens_path = self.token_dir / self.split_stats.tokens_file
        offsets_path = self.token_dir / self.split_stats.offsets_file

        self._tokens = np.load(tokens_path, mmap_mode="r")
        self._offsets = np.load(offsets_path)

        if self._tokens.ndim != 1 or self._tokens.dtype != np.uint16:
            raise ValueError(
                f"Expected 1D uint16 tokens array in {tokens_path}, "
                f"got shape={self._tokens.shape}, dtype={self._tokens.dtype}"
            )
        if (
            self._offsets.ndim != 1
            or self._offsets.size < 1
            or int(self._offsets[0]) != 0
            or int(self._offsets[-1]) != len(self._tokens)
            or bool(np.any(self._offsets[1:] < self._offsets[:-1]))
        ):
            raise ValueError(f"Invalid sequence offsets array in {offsets_path}")

        self._rng: torch.Generator | None = None
        if seed is not None:
            self._rng = torch.Generator()
            self._rng.manual_seed(seed)

        self._chunk_index = self._build_chunk_index()

    def _build_chunk_index(self) -> np.ndarray:
        chunks: list[tuple[int, int]] = []
        num_sequences = len(self._offsets) - 1
        for seq_idx in range(num_sequences):
            seq_len = int(self._offsets[seq_idx + 1] - self._offsets[seq_idx])
            start = 0
            while start < seq_len - 1:
                chunks.append((seq_idx, start))
                if start + self.context_length + 1 >= seq_len:
                    break
                start += self.stride
        if not chunks:
            return np.empty((0, 2), dtype=np.int64)
        return np.asarray(chunks, dtype=np.int64)

    @property
    def num_sequences(self) -> int:
        return len(self._offsets) - 1

    @property
    def total_tokens(self) -> int:
        return len(self._tokens)

    def __len__(self) -> int:
        return len(self._chunk_index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        seq_idx = int(self._chunk_index[idx, 0])
        start = int(self._chunk_index[idx, 1])

        seq_start = int(self._offsets[seq_idx])
        seq_end = int(self._offsets[seq_idx + 1])

        if self.random_crop:
            seq_len = seq_end - seq_start
            max_start = seq_len - (self.context_length + 1)
            if max_start <= 0:
                start = 0
            else:
                u = (
                    float(torch.rand((1,), generator=self._rng).item())
                    if self.bos_sample_prob > 0.0
                    else 1.0
                )
                if u < self.bos_sample_prob:
                    start = 0
                else:
                    start = int(torch.randint(0, max_start + 1, (1,), generator=self._rng).item())

        window_start = seq_start + start
        window_end = min(window_start + self.context_length + 1, seq_end)

        window = np.array(self._tokens[window_start:window_end], dtype=np.int64, copy=True)

        if self.pitch_shift_range > 0:
            low_shift, high_shift = valid_pitch_shift_bounds(
                window, self.pitch_shift_range, self.tokenizer
            )
            if low_shift < high_shift:
                shift = int(
                    torch.randint(low_shift, high_shift + 1, (1,), generator=self._rng).item()
                )
                if shift != 0:
                    window = transpose_tokens(window, shift, self.tokenizer)

        seq_x = window[:-1]
        seq_y = window[1:]
        valid_len = len(seq_x)

        input_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)
        target_ids = torch.full((self.context_length,), self.tokenizer.pad_id, dtype=torch.long)
        input_ids[:valid_len] = torch.from_numpy(seq_x)
        target_ids[:valid_len] = torch.from_numpy(seq_y)

        return input_ids, target_ids

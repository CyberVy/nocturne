"""Multi-corpus solo-piano MIDI scanning, quality filtering, dedup, and parallel tokenization."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import random
import re
import time
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nocturne.data.maestro import VALID_SPLITS, filter_tracks_by_split, load_maestro_metadata
from nocturne.tokenizer import (
    LENGTH_TOKEN_NAMES,
    STYLE_TOKEN_NAMES,
    PianoTokenizer,
    TokenizerConfig,
)

# Clean 305-token layout: 0..299 core piano/style tokens + 300..304 static LENGTH_* buckets.
CORPUS_TOKENIZER_CONFIG = TokenizerConfig(
    include_section_tokens=False,
    include_countdown_tokens=False,
    include_length_tokens=True,
)
COMPLETE_PIECE_MAX_TOKENS = 12_288
SHORT_CONTEXT_MAX_TOKENS = 4_096
DEDUP_MODES: tuple[str, ...] = ("strict", "recording", "off")
NAMED_COMPOSER_STYLES: frozenset[str] = frozenset(
    name for name in STYLE_TOKEN_NAMES if name not in ("STYLE_UNCOND", "COMPOSER_OTHER")
)

# Known transliteration variants normalized prior to PianoTokenizer.composer_to_style_token.
_COMPOSER_WORD_NORMALIZATION: dict[str, str] = {
    "rachmaninow": "rachmaninoff",
    "rakhmaninov": "rachmaninoff",
    "rakhmaninoff": "rachmaninoff",
    "rachmaninov": "rachmaninoff",
    "szopen": "chopin",
    "debussi": "debussy",
    "szubert": "schubert",
    "mocart": "mozart",
    "bakh": "bach",
}
_DEFAULT_CATALOG_BY_COMPOSER: dict[str, str] = {
    "bach": "bwv",
    "mozart": "k",
    "schubert": "d",
    "liszt": "s",
    "scarlatti": "k",
    "haydn": "hob",
}
_WORD_RE = re.compile(r"[a-z]+")
_CATALOG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "op",
        re.compile(
            r"\bop(?:us)?\.?\s*(?:posth\.?\s*)?(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    (
        "bwv",
        re.compile(
            r"\bbwv\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    (
        "k",
        re.compile(
            r"\b(?:kv|k)\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    (
        "d",
        re.compile(
            r"\bd\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    (
        "s",
        re.compile(
            r"\bs\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    ("hob", re.compile(r"\bhob\.?\s*([ivxlcdm]+\s*[:/]\s*\d+[a-z]?)")),
    (
        "woo",
        re.compile(
            r"\bwoo\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
    (
        "l",
        re.compile(
            r"\bl\.?\s*(\d+[a-z]?)"
            r"(?:\s*(?:[,;\-:]?\s*(?:no\.?|nr\.?|#)\s*|/\s*)(\d+[a-z]?))?"
        ),
    ),
)
_TITLE_STOPWORDS: frozenset[str] = frozenset(
    {
        "in",
        "for",
        "solo",
        "piano",
        "major",
        "minor",
        "flat",
        "sharp",
        "the",
        "a",
        "an",
        "and",
        "of",
        "no",
        "nr",
        "num",
        "number",
        "book",
        "vol",
        "volume",
        "de",
        "la",
        "le",
        "les",
        "du",
        "des",
        "en",
        "et",
        "i",
        "ii",
        "iii",
        "iv",
        "v",
    }
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_LEADING_MOVEMENT_RE = re.compile(r"^(?:no\.?\s*\d+|\d+)[.\s_-]+")

# Content-defined shingle parameters (40ms onset bins, 25% sampling via CRC32).
_SHINGLE_ONSET_BIN_MS = 40
_TIMING_NGRAM = 8
_PITCH_NGRAM = 16
_SHINGLE_SAMPLE_MASK = 3
_TIMING_MIN_MATCHES = 5
_TIMING_MIN_CONTAINMENT = 0.12
_PITCH_MIN_MATCHES = 8
_PITCH_MIN_CONTAINMENT = 0.15


def create_corpus_tokenizer() -> PianoTokenizer:
    """Return the canonical 305-token PianoTokenizer (LENGTH_* enabled, no section/countdown)."""
    return PianoTokenizer(CORPUS_TOKENIZER_CONFIG)


def _to_ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return ascii_only.strip().lower()


def normalize_composer_name(composer: str | None) -> str:
    """Normalize punctuation, accents, and known transliterations in composer metadata."""
    if composer is None:
        return ""
    cleaned = _to_ascii_lower(composer).replace("_", " ").replace("-", " ")
    if not cleaned:
        return ""

    def _replace_word(match: re.Match[str]) -> str:
        word = match.group(0)
        return _COMPOSER_WORD_NORMALIZATION.get(word, word)

    return _WORD_RE.sub(_replace_word, cleaned)


def map_composer_to_style(
    composer: str | None,
    tokenizer: PianoTokenizer | None = None,
) -> tuple[str, int]:
    """Normalize ``composer`` and map it to ``(style_name, style_token_id)``."""
    active_tokenizer = tokenizer or create_corpus_tokenizer()
    normalized = normalize_composer_name(composer)
    query: str | None = normalized if normalized else None
    style_name = active_tokenizer.composer_to_style_name(query)
    style_token_id = active_tokenizer.composer_to_style_token(query)
    return style_name, style_token_id


def canonical_composer_surname(composer: str) -> str:
    """Extract a canonical lowercase composer surname for leak-free title blocking."""
    normalized = normalize_composer_name(composer)
    if not normalized:
        return ""
    primary = normalized.split("/")[0].strip()
    if "," in primary:
        before_comma = _WORD_RE.findall(primary.split(",")[0])
        if before_comma:
            return before_comma[-1]
    words = _WORD_RE.findall(primary)
    return words[-1] if words else ""


def _strip_leading_zeros(num_str: str) -> str:
    stripped = num_str.lstrip("0")
    return stripped if stripped else "0"


def extract_canonical_work_keys(
    composer: str,
    title: str,
) -> tuple[tuple[tuple[str, str, str, str | None], ...], str | None]:
    """Extract catalog keys ``(composer, catalog, number, subnum)`` and fallback title key."""
    surname = canonical_composer_surname(composer)
    if not surname:
        return (), None

    norm_title = _to_ascii_lower(title).replace("_", " ")
    if not norm_title:
        return (), None

    catalog_keys: list[tuple[str, str, str, str | None]] = []
    seen_keys: set[tuple[str, str, str, str | None]] = set()
    for cat_type, pattern in _CATALOG_PATTERNS:
        for match in pattern.finditer(norm_title):
            raw_num = re.sub(r"\s+", "", match.group(1))
            num = _strip_leading_zeros(raw_num) if raw_num[0].isdigit() else raw_num
            raw_sub = match.group(2) if match.lastindex and match.lastindex >= 2 else None
            subnum = _strip_leading_zeros(raw_sub) if raw_sub else None
            key = (surname, cat_type, num, subnum)
            if key not in seen_keys:
                seen_keys.add(key)
                catalog_keys.append(key)

    if catalog_keys:
        return tuple(catalog_keys), None

    # Fallback normalized title key when no catalog number is present.
    stripped = _LEADING_MOVEMENT_RE.sub("", norm_title)
    tokens = [
        tok
        for tok in _NON_ALNUM_RE.split(stripped)
        if tok and tok not in _TITLE_STOPWORDS and not tok.isdigit()
    ]
    joined = " ".join(tokens)
    if len(tokens) >= 2 and len(joined) >= 8:
        return (), f"{surname}::{joined}"
    return (), None


@dataclass(frozen=True)
class CorpusEntry:
    """Unified metadata record for a candidate MIDI performance across corpora."""

    source: str
    split: str
    entry_id: str
    midi_path: Path
    composer: str
    title: str
    style_name: str
    style_token_id: int
    duration_hint_sec: float | None = None
    artist: str | None = None
    composition_id: str | None = None
    quality_label: str | None = None
    audio_score: float | None = None


@dataclass(frozen=True)
class QualityFilterConfig:
    """Thresholds for filtering degenerate, truncated, or noisy MIDI performances."""

    min_duration_sec: float = 30.0
    max_duration_sec: float = 900.0
    min_notes: int = 80
    min_note_density: float = 0.8
    max_note_density: float = 40.0
    max_silence_ratio: float = 0.45
    max_silence_gap_sec: float = 12.0
    min_unique_pitches: int = 12
    min_pitch_span: int = 18
    max_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MidiQualityMetrics:
    """Quality statistics derived directly from a v2 encoded token sequence."""

    num_tokens: int
    token_duration_ms: int
    duration_sec: float
    note_count: int
    note_density: float
    unique_pitches: int
    pitch_span: int
    silence_ratio: float
    max_silence_gap_sec: float
    first_onset_sec: float


@dataclass(frozen=True)
class MidiFingerprint:
    """Offset-invariant content fingerprint for leak-free deduplication."""

    exact_hash: str
    timing_shingles: frozenset[int]
    pitch_shingles: frozenset[int]


@dataclass(frozen=True)
class ReferenceDedupIndex:
    """Read-only index of MAESTRO validation/test tracks for leak-free deduplication."""

    ref_labels: tuple[str, ...]
    exact_hashes: dict[str, int]
    timing_index: dict[int, tuple[int, ...]]
    timing_sizes: tuple[int, ...]
    pitch_index: dict[int, tuple[int, ...]]
    pitch_sizes: tuple[int, ...]
    exact_catalog_keys: dict[tuple[str, str, str, str], int]
    whole_catalog_keys: dict[tuple[str, str, str], int]
    any_catalog_keys: dict[tuple[str, str, str], int]
    title_keys: dict[str, int]

    def match_canonical_title(self, composer: str, title: str) -> str | None:
        """Return matching reference label if ``(composer, title)`` overlaps a val/test work."""
        catalog_keys, fallback_title = extract_canonical_work_keys(composer, title)
        for surname, cat_type, num, subnum in catalog_keys:
            base_key = (surname, cat_type, num)
            if subnum is not None:
                exact_hit = self.exact_catalog_keys.get((surname, cat_type, num, subnum))
                if exact_hit is not None:
                    return self.ref_labels[exact_hit]
                whole_hit = self.whole_catalog_keys.get(base_key)
                if whole_hit is not None:
                    return self.ref_labels[whole_hit]
            else:
                any_hit = self.any_catalog_keys.get(base_key)
                if any_hit is not None:
                    return self.ref_labels[any_hit]

        if fallback_title is not None:
            title_hit = self.title_keys.get(fallback_title)
            if title_hit is not None:
                return self.ref_labels[title_hit]
        return None

    def match_fingerprint(
        self,
        fingerprint: MidiFingerprint,
        dedup_mode: str = "strict",
    ) -> tuple[str, str] | None:
        """Return ``(drop_reason, ref_label)`` if ``fingerprint`` matches a val/test track."""
        if dedup_mode == "off":
            return None

        exact_hit = self.exact_hashes.get(fingerprint.exact_hash)
        if exact_hit is not None:
            return "dedup_exact_content", self.ref_labels[exact_hit]

        timing_match = self._match_shingles(
            shingles=fingerprint.timing_shingles,
            index=self.timing_index,
            ref_sizes=self.timing_sizes,
            min_matches=_TIMING_MIN_MATCHES,
            min_containment=_TIMING_MIN_CONTAINMENT,
        )
        if timing_match is not None:
            return "dedup_near_timing", self.ref_labels[timing_match]

        if dedup_mode == "strict":
            pitch_match = self._match_shingles(
                shingles=fingerprint.pitch_shingles,
                index=self.pitch_index,
                ref_sizes=self.pitch_sizes,
                min_matches=_PITCH_MIN_MATCHES,
                min_containment=_PITCH_MIN_CONTAINMENT,
            )
            if pitch_match is not None:
                return "dedup_near_score", self.ref_labels[pitch_match]

        return None

    @staticmethod
    def _match_shingles(
        shingles: frozenset[int],
        index: dict[int, tuple[int, ...]],
        ref_sizes: tuple[int, ...],
        min_matches: int,
        min_containment: float,
    ) -> int | None:
        if len(shingles) < min_matches:
            return None
        hit_counts: Counter[int] = Counter()
        for shingle in shingles:
            refs = index.get(shingle)
            if refs is not None:
                for ref_idx in refs:
                    hit_counts[ref_idx] += 1
        if not hit_counts:
            return None

        best_ref: int | None = None
        best_ratio = 0.0
        query_size = len(shingles)
        for ref_idx, hits in hit_counts.items():
            if hits < min_matches:
                continue
            denom = min(query_size, ref_sizes[ref_idx])
            if denom <= 0:
                continue
            ratio = hits / float(denom)
            if ratio >= min_containment and ratio > best_ratio:
                best_ratio = ratio
                best_ref = ref_idx
        return best_ref


@dataclass(frozen=True)
class TokenizedPiece:
    """Accepted tokenized piece stored in compact uint16 form."""

    entry: CorpusEntry
    tokens: np.ndarray
    metrics: MidiQualityMetrics
    exact_hash: str
    length_bucket: str


@dataclass(frozen=True)
class CorpusProcessResult:
    """Aggregated results and drop statistics from processing a batch of CorpusEntry items."""

    pieces: list[TokenizedPiece]
    drop_reasons: Counter[str]
    dedup_samples: list[dict[str, str]]


def analyze_tokens_and_fingerprint(
    tokens: Sequence[int],
    tokenizer: PianoTokenizer,
) -> tuple[MidiQualityMetrics, MidiFingerprint]:
    """Compute quality metrics and content fingerprints in a single pass over v2 tokens."""
    ts_start = tokenizer.time_shift_offset
    pedal_off = tokenizer.pedal_off_id
    note_start = tokenizer.note_on_offset
    dur_start = tokenizer.duration_offset
    vel_start = tokenizer.velocity_offset
    min_pitch = tokenizer.config.min_pitch
    step_ms = tokenizer.config.time_step_ms
    dur_bins = tokenizer.duration_bins_ms
    default_dur_ms = tokenizer.config.default_duration_ms

    current_ms = 0
    notes: list[tuple[int, int, int]] = []
    num_tokens = len(tokens)
    idx = 0
    while idx < num_tokens:
        tok = int(tokens[idx])
        if ts_start <= tok < pedal_off:
            current_ms += (tok - ts_start + 1) * step_ms
        elif note_start <= tok < dur_start:
            pitch = min_pitch + (tok - note_start)
            dur_ms = default_dur_ms
            if idx + 1 < num_tokens:
                next_tok = int(tokens[idx + 1])
                if dur_start <= next_tok < vel_start:
                    dur_ms = dur_bins[next_tok - dur_start]
                    idx += 1
            notes.append((current_ms, pitch, dur_ms))
        idx += 1

    token_duration_ms = current_ms
    note_count = len(notes)
    if note_count == 0:
        empty_metrics = MidiQualityMetrics(
            num_tokens=num_tokens,
            token_duration_ms=token_duration_ms,
            duration_sec=token_duration_ms / 1000.0,
            note_count=0,
            note_density=0.0,
            unique_pitches=0,
            pitch_span=0,
            silence_ratio=1.0,
            max_silence_gap_sec=token_duration_ms / 1000.0,
            first_onset_sec=token_duration_ms / 1000.0,
        )
        empty_fp = MidiFingerprint(
            exact_hash=hashlib.sha256(b"").hexdigest(),
            timing_shingles=frozenset(),
            pitch_shingles=frozenset(),
        )
        return empty_metrics, empty_fp

    first_onset_ms = notes[0][0]
    pitches_seen: set[int] = set()
    min_seen_pitch = 128
    max_seen_pitch = -1

    cur_start, first_pitch, first_dur = notes[0]
    cur_end = cur_start + first_dur
    pitches_seen.add(first_pitch)
    min_seen_pitch = first_pitch
    max_seen_pitch = first_pitch
    active_ms = 0
    max_gap_ms = 0

    for onset_ms, pitch, dur_ms in notes[1:]:
        pitches_seen.add(pitch)
        min_seen_pitch = min(min_seen_pitch, pitch)
        max_seen_pitch = max(max_seen_pitch, pitch)

        end_ms = onset_ms + dur_ms
        if onset_ms <= cur_end:
            cur_end = max(cur_end, end_ms)
        else:
            active_ms += cur_end - cur_start
            gap_ms = onset_ms - cur_end
            max_gap_ms = max(max_gap_ms, gap_ms)
            cur_start = onset_ms
            cur_end = end_ms

    active_ms += cur_end - cur_start
    last_end_ms = cur_end
    trailing_gap_ms = max(0, token_duration_ms - last_end_ms)
    max_gap_ms = max(max_gap_ms, trailing_gap_ms)

    span_ms = max(last_end_ms, token_duration_ms)
    active_span_ms = max(1, last_end_ms - first_onset_ms)
    silence_ratio = max(0.0, 1.0 - (active_ms / float(span_ms))) if span_ms > 0 else 1.0
    note_density = note_count / (active_span_ms / 1000.0)

    metrics = MidiQualityMetrics(
        num_tokens=num_tokens,
        token_duration_ms=token_duration_ms,
        duration_sec=span_ms / 1000.0,
        note_count=note_count,
        note_density=note_density,
        unique_pitches=len(pitches_seen),
        pitch_span=max_seen_pitch - min_seen_pitch,
        silence_ratio=silence_ratio,
        max_silence_gap_sec=max_gap_ms / 1000.0,
        first_onset_sec=first_onset_ms / 1000.0,
    )

    # Exact offset-invariant quantized hash (50ms inter-onset steps + pitch).
    exact_buf = bytearray(note_count * 3)
    prev_onset_ms = first_onset_ms
    for i, (onset_ms, pitch, _) in enumerate(notes):
        dt_bin = min(65_535, max(0, round((onset_ms - prev_onset_ms) / 50.0)))
        prev_onset_ms = onset_ms
        base = i * 3
        exact_buf[base] = (dt_bin >> 8) & 0xFF
        exact_buf[base + 1] = dt_bin & 0xFF
        exact_buf[base + 2] = pitch
    exact_hash = hashlib.sha256(exact_buf).hexdigest()

    # Canonical 40ms onset-binned note stream for chord-roll-tolerant shingles.
    binned = sorted(
        {((onset_ms - first_onset_ms) // _SHINGLE_ONSET_BIN_MS, pitch) for onset_ms, pitch, _ in notes}
    )
    num_binned = len(binned)
    timing_shingles: set[int] = set()
    pitch_shingles: set[int] = set()

    if num_binned >= _TIMING_NGRAM:
        timing_buf = bytearray(num_binned * 2)
        prev_bin = binned[0][0]
        for i, (bin_t, pitch) in enumerate(binned):
            delta_bin = 0 if i == 0 else min(30, bin_t - prev_bin)
            prev_bin = bin_t
            timing_buf[2 * i] = pitch
            timing_buf[2 * i + 1] = delta_bin
        timing_bytes = bytes(timing_buf)
        window_bytes = _TIMING_NGRAM * 2
        for i in range(num_binned - _TIMING_NGRAM + 1):
            start_b = i * 2
            crc = zlib.crc32(timing_bytes[start_b : start_b + window_bytes])
            if (crc & _SHINGLE_SAMPLE_MASK) == 0:
                timing_shingles.add(crc)

    if num_binned >= _PITCH_NGRAM:
        pitch_bytes = bytes(pitch for _, pitch in binned)
        for i in range(num_binned - _PITCH_NGRAM + 1):
            crc = zlib.crc32(pitch_bytes[i : i + _PITCH_NGRAM])
            if (crc & _SHINGLE_SAMPLE_MASK) == 0:
                pitch_shingles.add(crc)

    fingerprint = MidiFingerprint(
        exact_hash=exact_hash,
        timing_shingles=frozenset(timing_shingles),
        pitch_shingles=frozenset(pitch_shingles),
    )
    return metrics, fingerprint


def evaluate_quality(metrics: MidiQualityMetrics, config: QualityFilterConfig) -> str | None:
    """Return ``None`` if ``metrics`` passes ``config``, else a canonical drop reason string."""
    if metrics.note_count < config.min_notes:
        return "quality_min_notes"
    if metrics.duration_sec < config.min_duration_sec:
        return "quality_min_duration"
    if metrics.duration_sec > config.max_duration_sec:
        return "quality_max_duration"
    if metrics.note_density < config.min_note_density:
        return "quality_min_density"
    if metrics.note_density > config.max_note_density:
        return "quality_max_density"
    if metrics.first_onset_sec > config.max_silence_gap_sec:
        return "quality_leading_silence"
    if metrics.max_silence_gap_sec > config.max_silence_gap_sec:
        return "quality_silence_gap"
    if metrics.silence_ratio > config.max_silence_ratio:
        return "quality_silence_ratio"
    if metrics.unique_pitches < config.min_unique_pitches:
        return "quality_min_unique_pitches"
    if metrics.pitch_span < config.min_pitch_span:
        return "quality_min_pitch_span"
    if config.max_tokens is not None and metrics.num_tokens > config.max_tokens:
        return "quality_max_tokens"
    return None


def build_reference_dedup_index(
    entries: Sequence[CorpusEntry],
    fingerprints: Sequence[MidiFingerprint],
) -> ReferenceDedupIndex:
    """Build a compact inverted index over MAESTRO validation + test reference tracks."""
    if len(entries) != len(fingerprints):
        raise ValueError(
            f"entries ({len(entries)}) and fingerprints ({len(fingerprints)}) must match"
        )

    ref_labels: list[str] = []
    exact_hashes: dict[str, int] = {}
    timing_postings: dict[int, list[int]] = {}
    pitch_postings: dict[int, list[int]] = {}
    timing_sizes: list[int] = []
    pitch_sizes: list[int] = []
    exact_catalog_keys: dict[tuple[str, str, str, str], int] = {}
    whole_catalog_keys: dict[tuple[str, str, str], int] = {}
    any_catalog_keys: dict[tuple[str, str, str], int] = {}
    title_keys: dict[str, int] = {}

    for ref_idx, (entry, fp) in enumerate(zip(entries, fingerprints, strict=True)):
        label = f"{entry.split}:{entry.entry_id} ({entry.composer} - {entry.title})"
        ref_labels.append(label)
        exact_hashes.setdefault(fp.exact_hash, ref_idx)

        timing_sizes.append(len(fp.timing_shingles))
        for shingle in fp.timing_shingles:
            timing_postings.setdefault(shingle, []).append(ref_idx)

        pitch_sizes.append(len(fp.pitch_shingles))
        for shingle in fp.pitch_shingles:
            pitch_postings.setdefault(shingle, []).append(ref_idx)

        catalog_keys, fallback_title = extract_canonical_work_keys(entry.composer, entry.title)
        for surname, cat_type, num, subnum in catalog_keys:
            base_key = (surname, cat_type, num)
            any_catalog_keys.setdefault(base_key, ref_idx)
            if subnum is not None:
                exact_catalog_keys.setdefault((surname, cat_type, num, subnum), ref_idx)
            else:
                whole_catalog_keys.setdefault(base_key, ref_idx)
        if fallback_title is not None:
            title_keys.setdefault(fallback_title, ref_idx)

    return ReferenceDedupIndex(
        ref_labels=tuple(ref_labels),
        exact_hashes=exact_hashes,
        timing_index={k: tuple(v) for k, v in timing_postings.items()},
        timing_sizes=tuple(timing_sizes),
        pitch_index={k: tuple(v) for k, v in pitch_postings.items()},
        pitch_sizes=tuple(pitch_sizes),
        exact_catalog_keys=exact_catalog_keys,
        whole_catalog_keys=whole_catalog_keys,
        any_catalog_keys=any_catalog_keys,
        title_keys=title_keys,
    )


def scan_maestro_corpus(
    maestro_dir: str | Path,
    tokenizer: PianoTokenizer | None = None,
    splits: Sequence[str] = VALID_SPLITS,
    max_tracks: int | None = None,
) -> tuple[dict[str, list[CorpusEntry]], Counter[str]]:
    """Scan MAESTRO v3.0.0 metadata into CorpusEntry lists per official split."""
    active_tokenizer = tokenizer or create_corpus_tokenizer()
    tracks = load_maestro_metadata(maestro_dir, verify_files=True)
    by_split: dict[str, list[CorpusEntry]] = {}
    drops: Counter[str] = Counter()

    for split in splits:
        split_tracks = filter_tracks_by_split(tracks, split)
        if max_tracks is not None:
            split_tracks = split_tracks[:max_tracks]
        entries: list[CorpusEntry] = []
        for track in split_tracks:
            style_name, style_id = map_composer_to_style(
                track.canonical_composer,
                active_tokenizer,
            )
            entries.append(
                CorpusEntry(
                    source="maestro",
                    split=split,
                    entry_id=track.midi_filename,
                    midi_path=track.midi_path,
                    composer=track.canonical_composer,
                    title=track.canonical_title,
                    style_name=style_name,
                    style_token_id=style_id,
                    duration_hint_sec=track.duration,
                )
            )
        by_split[split] = entries
    return by_split, drops


def _parse_duration_hint(raw: str | None) -> float | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    if ":" in text:
        parts = text.split(":")
        try:
            total = 0.0
            for part in parts:
                total = total * 60.0 + float(part)
            return total
        except ValueError:
            return None
    return None


def _resolve_atepp_csv(atepp_dir: Path, csv_path: Path | None) -> Path:
    if csv_path is not None:
        if not csv_path.is_file():
            raise FileNotFoundError(f"ATEPP metadata CSV not found: {csv_path}")
        return csv_path
    candidates = [
        atepp_dir / "ATEPP-metadata-1.2.csv",
        atepp_dir / "ATEPP-metadata-1.1.csv",
        atepp_dir.parent / "ATEPP-metadata-1.2.csv",
        atepp_dir.parent / "ATEPP-metadata-1.1.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not locate ATEPP metadata CSV under {atepp_dir} or {atepp_dir.parent}; "
        "pass --atepp-csv explicitly."
    )


def _resolve_atepp_midi_roots(atepp_dir: Path) -> list[Path]:
    roots: list[Path] = [atepp_dir]
    for name in ("ATEPP-1.2", "ATEPP-1.1", "ATEPP-master-1.2", "ATEPP-master-1.1"):
        sub = atepp_dir / name
        if sub.is_dir():
            roots.append(sub)
    if atepp_dir.is_dir():
        for child in sorted(atepp_dir.iterdir()):
            if child.is_dir() and child not in roots:
                roots.append(child)
    return roots


def _locate_relative_midi(roots: Sequence[Path], rel_path: str) -> Path | None:
    rel_clean = rel_path.strip().lstrip("/")
    if not rel_clean:
        return None
    variants = [rel_clean]
    nfc = unicodedata.normalize("NFC", rel_clean)
    if nfc != rel_clean:
        variants.append(nfc)
    nfd = unicodedata.normalize("NFD", rel_clean)
    if nfd not in variants:
        variants.append(nfd)
    for root in roots:
        for variant in variants:
            candidate = root / variant
            if candidate.is_file():
                return candidate
    return None


def _atepp_title_from_row(midi_rel_path: str, track_name: str) -> str:
    parts = [p.replace("_", " ").strip() for p in Path(midi_rel_path).parts[1:-1] if p.strip()]
    clean_track = track_name.replace("_", " ").strip()
    if clean_track and (not parts or parts[-1].lower() != clean_track.lower()):
        parts.append(clean_track)
    return ", ".join(parts) if parts else clean_track


def scan_atepp_corpus(
    atepp_dir: str | Path,
    tokenizer: PianoTokenizer | None = None,
    *,
    csv_path: str | Path | None = None,
    allowed_qualities: Sequence[str] = ("", "high quality"),
    max_per_composition: int | None = 5,
    max_tracks: int | None = None,
) -> tuple[list[CorpusEntry], Counter[str]]:
    """Scan ATEPP v1.2/v1.1 metadata, apply quality & per-composition diversity caps."""
    active_tokenizer = tokenizer or create_corpus_tokenizer()
    base_dir = Path(atepp_dir)
    resolved_csv = _resolve_atepp_csv(base_dir, Path(csv_path) if csv_path is not None else None)
    midi_roots = _resolve_atepp_midi_roots(base_dir)
    allowed_set = {q.strip().lower() for q in allowed_qualities}

    drops: Counter[str] = Counter()
    grouped: dict[str, list[CorpusEntry]] = {}

    with resolved_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_idx, row in enumerate(reader):
            raw_quality = (row.get("quality") or "").strip().lower()
            if raw_quality not in allowed_set:
                reason_tag = re.sub(r"\s+", "_", raw_quality) if raw_quality else "empty"
                drops[f"atepp_quality:{reason_tag}"] += 1
                continue

            midi_rel = (row.get("midi_path") or "").strip()
            midi_path = _locate_relative_midi(midi_roots, midi_rel)
            if midi_path is None:
                drops["atepp_missing_file"] += 1
                continue

            composer = (row.get("composer") or "").strip()
            track_name = (row.get("track") or "").strip()
            title = _atepp_title_from_row(midi_rel, track_name)
            style_name, style_id = map_composer_to_style(composer, active_tokenizer)
            artist_id = (row.get("artist_id") or "").strip() or (row.get("artist") or "").strip()
            perf_id = (row.get("perf_id") or "").strip() or midi_rel or f"row_{row_idx}"
            comp_id = (row.get("composition_id") or "").strip()
            if not comp_id:
                comp_id = f"{normalize_composer_name(composer)}::{_to_ascii_lower(title)}"

            entry = CorpusEntry(
                source="atepp",
                split="train",
                entry_id=perf_id,
                midi_path=midi_path,
                composer=composer,
                title=title,
                style_name=style_name,
                style_token_id=style_id,
                duration_hint_sec=_parse_duration_hint(row.get("track_duration")),
                artist=artist_id or None,
                composition_id=comp_id,
                quality_label=raw_quality,
            )
            grouped.setdefault(comp_id, []).append(entry)

    selected: list[CorpusEntry] = []
    for comp_id in sorted(grouped):
        candidates = grouped[comp_id]
        # Prioritize 'high quality' live/clean recordings, then deterministic tie-breakers.
        candidates.sort(
            key=lambda item: (
                0 if item.quality_label == "high quality" else 1,
                item.artist or "",
                item.entry_id,
                str(item.midi_path),
            )
        )
        if max_per_composition is None or max_per_composition <= 0:
            selected.extend(candidates)
            continue

        picked: list[CorpusEntry] = []
        deferred: list[CorpusEntry] = []
        seen_artists: set[str] = set()
        for item in candidates:
            artist_key = item.artist or ""
            if artist_key and artist_key not in seen_artists:
                picked.append(item)
                seen_artists.add(artist_key)
                if len(picked) >= max_per_composition:
                    break
            else:
                deferred.append(item)

        if len(picked) < max_per_composition:
            remaining = max_per_composition - len(picked)
            picked.extend(deferred[:remaining])

        selected.extend(picked)
        dropped_cap = len(candidates) - len(picked)
        if dropped_cap > 0:
            drops["atepp_composition_cap"] += dropped_cap

    selected.sort(key=lambda item: (str(item.midi_path), item.entry_id))
    if max_tracks is not None and len(selected) > max_tracks:
        drops["atepp_max_tracks_cap"] += len(selected) - max_tracks
        selected = selected[:max_tracks]
    return selected, drops


def _resolve_aria_root(aria_dir: Path) -> Path:
    if (aria_dir / "metadata.json").is_file() and (aria_dir / "data").is_dir():
        return aria_dir
    nested = aria_dir / "aria-midi-v1-unique-ext"
    if (nested / "metadata.json").is_file() and (nested / "data").is_dir():
        return nested
    if aria_dir.is_dir():
        for child in sorted(aria_dir.iterdir()):
            if child.is_dir() and (child / "metadata.json").is_file() and (child / "data").is_dir():
                return child
    raise FileNotFoundError(
        f"Could not find Aria-MIDI metadata.json + data/ directory under {aria_dir}"
    )


def _aria_title_from_meta(meta: dict[str, Any], composer: str) -> str:
    parts: list[str] = []
    form = str(meta.get("form") or "").replace("_", " ").strip()
    if form:
        parts.append(form)

    raw_opus = str(meta.get("opus") or "").strip()
    raw_piece_num = str(meta.get("piece_number") or "").strip()
    if raw_opus:
        low_opus = _to_ascii_lower(raw_opus)
        has_prefix = any(
            low_opus.startswith(prefix)
            for prefix in ("op", "bwv", "kv", "k.", "k ", "d.", "d ", "s.", "s ", "hob", "woo", "l")
        )
        if has_prefix:
            opus_str = raw_opus
        else:
            surname = canonical_composer_surname(composer)
            default_cat = _DEFAULT_CATALOG_BY_COMPOSER.get(surname, "op")
            opus_str = f"{default_cat}. {raw_opus}"
        if raw_piece_num:
            parts.append(f"{opus_str}, No. {raw_piece_num}")
        else:
            parts.append(opus_str)
    elif raw_piece_num:
        parts.append(f"No. {raw_piece_num}")

    key_sig = str(meta.get("key_signature") or "").replace("_", " ").strip()
    if key_sig:
        parts.append(key_sig)
    return " ".join(parts)


def scan_aria_corpus(
    aria_dir: str | Path,
    tokenizer: PianoTokenizer | None = None,
    *,
    min_audio_score: float = 0.90,
    allowed_genres: Sequence[str] | None = ("classical", ""),
    max_tracks: int | None = None,
) -> tuple[list[CorpusEntry], Counter[str]]:
    """Scan Aria-MIDI v1 unique (zero-padded stem -> unpadded metadata.json key mapping)."""
    active_tokenizer = tokenizer or create_corpus_tokenizer()
    root = _resolve_aria_root(Path(aria_dir))
    metadata_path = root / "metadata.json"
    data_root = root / "data"

    raw_metadata: dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
    allowed_genre_set = (
        {g.strip().lower() for g in allowed_genres} if allowed_genres is not None else None
    )

    midi_paths = sorted(data_root.rglob("*.mid"))
    drops: Counter[str] = Counter()
    entries: list[CorpusEntry] = []

    for midi_path in midi_paths:
        stem_parts = midi_path.stem.split("_")
        try:
            meta_key = str(int(stem_parts[0]))
        except ValueError:
            drops["aria_invalid_filename"] += 1
            continue
        segment_key = stem_parts[1] if len(stem_parts) > 1 else "0"

        record = raw_metadata.get(meta_key)
        if not isinstance(record, dict):
            drops["aria_missing_metadata"] += 1
            continue

        meta = record.get("metadata")
        if not isinstance(meta, dict):
            meta = {}

        raw_genre = meta.get("genre")
        norm_genre = str(raw_genre).strip().lower() if raw_genre is not None else ""
        if allowed_genre_set is not None and norm_genre not in allowed_genre_set:
            drops["aria_non_classical"] += 1
            continue

        audio_scores = record.get("audio_scores")
        score_val: float | None = None
        if isinstance(audio_scores, dict) and segment_key in audio_scores:
            try:
                score_val = float(audio_scores[segment_key])
            except (TypeError, ValueError):
                score_val = None
        if score_val is None:
            drops["aria_missing_audio_score"] += 1
            continue
        if score_val < min_audio_score:
            drops["aria_low_audio_score"] += 1
            continue

        composer = str(meta.get("composer") or "").strip()
        title = _aria_title_from_meta(meta, composer)
        style_name, style_id = map_composer_to_style(composer, active_tokenizer)
        performer = str(meta.get("performer") or "").strip() or None

        entries.append(
            CorpusEntry(
                source="aria",
                split="train",
                entry_id=f"{meta_key}_{segment_key}",
                midi_path=midi_path,
                composer=composer,
                title=title,
                style_name=style_name,
                style_token_id=style_id,
                artist=performer,
                audio_score=score_val,
            )
        )

    if max_tracks is not None and len(entries) > max_tracks:
        drops["aria_max_tracks_cap"] += len(entries) - max_tracks
        entries = entries[:max_tracks]
    return entries, drops


# ---------------------------------------------------------------------------
# Multiprocessing-safe tokenization, quality filtering, and content dedup
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _WorkerState:
    tokenizer: PianoTokenizer
    quality_config: QualityFilterConfig | None
    dedup_index: ReferenceDedupIndex | None
    dedup_mode: str
    fail_on_parse_error: bool


@dataclass(frozen=True)
class _WorkerOutput:
    entry_idx: int
    accepted: bool
    drop_reason: str | None
    tokens_bytes: bytes | None
    metrics: MidiQualityMetrics | None
    exact_hash: str | None
    matched_ref: str | None


_WORKER_STATE: _WorkerState | None = None


def _init_worker(
    tokenizer_config: TokenizerConfig,
    quality_config: QualityFilterConfig | None,
    dedup_index: ReferenceDedupIndex | None,
    dedup_mode: str,
    fail_on_parse_error: bool,
) -> None:
    global _WORKER_STATE
    _WORKER_STATE = _WorkerState(
        tokenizer=PianoTokenizer(tokenizer_config),
        quality_config=quality_config,
        dedup_index=dedup_index,
        dedup_mode=dedup_mode,
        fail_on_parse_error=fail_on_parse_error,
    )


def _run_worker_task(task: tuple[int, str]) -> _WorkerOutput:
    assert _WORKER_STATE is not None
    entry_idx, midi_path_str = task
    state = _WORKER_STATE

    try:
        tokens = state.tokenizer.encode_midi_file(
            midi_path_str,
            add_bos=True,
            add_eos=True,
            style=None,
        )
    except Exception:
        if state.fail_on_parse_error:
            raise
        return _WorkerOutput(
            entry_idx=entry_idx,
            accepted=False,
            drop_reason="midi_parse_error",
            tokens_bytes=None,
            metrics=None,
            exact_hash=None,
            matched_ref=None,
        )

    metrics, fingerprint = analyze_tokens_and_fingerprint(tokens, state.tokenizer)

    if state.quality_config is not None:
        quality_drop = evaluate_quality(metrics, state.quality_config)
        if quality_drop is not None:
            return _WorkerOutput(
                entry_idx=entry_idx,
                accepted=False,
                drop_reason=quality_drop,
                tokens_bytes=None,
                metrics=metrics,
                exact_hash=fingerprint.exact_hash,
                matched_ref=None,
            )

    if state.dedup_index is not None and state.dedup_mode != "off":
        dedup_hit = state.dedup_index.match_fingerprint(fingerprint, dedup_mode=state.dedup_mode)
        if dedup_hit is not None:
            drop_reason, matched_ref = dedup_hit
            return _WorkerOutput(
                entry_idx=entry_idx,
                accepted=False,
                drop_reason=drop_reason,
                tokens_bytes=None,
                metrics=metrics,
                exact_hash=fingerprint.exact_hash,
                matched_ref=matched_ref,
            )

    tokens_arr = np.asarray(tokens, dtype=np.uint16)
    return _WorkerOutput(
        entry_idx=entry_idx,
        accepted=True,
        drop_reason=None,
        tokens_bytes=tokens_arr.tobytes(),
        metrics=metrics,
        exact_hash=fingerprint.exact_hash,
        matched_ref=None,
    )


def process_entries(
    entries: Sequence[CorpusEntry],
    tokenizer: PianoTokenizer,
    *,
    quality_config: QualityFilterConfig | None = None,
    dedup_index: ReferenceDedupIndex | None = None,
    dedup_mode: str = "strict",
    check_canonical_title: bool = True,
    seen_exact_hashes: set[str] | None = None,
    workers: int = 1,
    chunksize: int = 16,
    fail_on_parse_error: bool = False,
    progress_label: str | None = None,
    progress_every: int = 1000,
    max_dedup_samples: int = 30,
) -> CorpusProcessResult:
    """Filter, deduplicate, and tokenize ``entries`` into compact uint16 sequences."""
    if dedup_mode not in DEDUP_MODES:
        raise ValueError(f"Invalid dedup_mode '{dedup_mode}'; expected one of {DEDUP_MODES}")

    drops: Counter[str] = Counter()
    dedup_samples: list[dict[str, str]] = []
    tasks: list[tuple[int, str]] = []

    # Fast pre-parse canonical (composer, title) blocking in strict mode.
    run_title_block = (
        dedup_index is not None and dedup_mode == "strict" and check_canonical_title
    )
    for idx, entry in enumerate(entries):
        if run_title_block:
            assert dedup_index is not None
            matched_ref = dedup_index.match_canonical_title(entry.composer, entry.title)
            if matched_ref is not None:
                drops["dedup_canonical_title"] += 1
                if len(dedup_samples) < max_dedup_samples:
                    dedup_samples.append(
                        {
                            "reason": "dedup_canonical_title",
                            "source": entry.source,
                            "entry_id": entry.entry_id,
                            "composer": entry.composer,
                            "title": entry.title,
                            "matched_ref": matched_ref,
                        }
                    )
                continue
        tasks.append((idx, str(entry.midi_path)))

    pieces: list[TokenizedPiece] = []
    start_time = time.perf_counter()
    total_tasks = len(tasks)
    processed = 0

    def _consume(out: _WorkerOutput) -> None:
        nonlocal processed
        processed += 1
        entry = entries[out.entry_idx]

        if not out.accepted:
            reason = out.drop_reason or "unknown_drop"
            drops[reason] += 1
            if out.matched_ref is not None and len(dedup_samples) < max_dedup_samples:
                dedup_samples.append(
                    {
                        "reason": reason,
                        "source": entry.source,
                        "entry_id": entry.entry_id,
                        "composer": entry.composer,
                        "title": entry.title,
                        "matched_ref": out.matched_ref,
                    }
                )
        else:
            assert out.tokens_bytes is not None
            assert out.metrics is not None
            assert out.exact_hash is not None

            if seen_exact_hashes is not None:
                if out.exact_hash in seen_exact_hashes:
                    drops["dedup_train_duplicate"] += 1
                    return
                seen_exact_hashes.add(out.exact_hash)

            tokens_u16 = np.frombuffer(out.tokens_bytes, dtype=np.uint16).copy()
            length_tok = tokenizer.duration_ms_to_length_token(float(out.metrics.token_duration_ms))
            length_bucket = tokenizer.token_to_name(length_tok)
            pieces.append(
                TokenizedPiece(
                    entry=entry,
                    tokens=tokens_u16,
                    metrics=out.metrics,
                    exact_hash=out.exact_hash,
                    length_bucket=length_bucket,
                )
            )

        if (
            progress_label
            and progress_every > 0
            and processed % progress_every == 0
            and processed < total_tasks
        ):
            elapsed = time.perf_counter() - start_time
            print(
                f"    [{progress_label}] processed {processed:,}/{total_tasks:,} "
                f"(accepted={len(pieces):,}, {elapsed:.1f}s)...",
                flush=True,
            )

    if total_tasks == 0:
        return CorpusProcessResult(pieces=pieces, drop_reasons=drops, dedup_samples=dedup_samples)

    effective_workers = max(1, min(int(workers), total_tasks))
    if effective_workers == 1:
        _init_worker(
            tokenizer.config,
            quality_config,
            dedup_index,
            dedup_mode,
            fail_on_parse_error,
        )
        for task in tasks:
            _consume(_run_worker_task(task))
    else:
        with mp.Pool(
            processes=effective_workers,
            initializer=_init_worker,
            initargs=(
                tokenizer.config,
                quality_config,
                dedup_index,
                dedup_mode,
                fail_on_parse_error,
            ),
        ) as pool:
            for out in pool.imap(_run_worker_task, tasks, chunksize=max(1, chunksize)):
                _consume(out)

    return CorpusProcessResult(pieces=pieces, drop_reasons=drops, dedup_samples=dedup_samples)


def tokenize_reference_split(
    entries: Sequence[CorpusEntry],
    tokenizer: PianoTokenizer,
) -> tuple[list[TokenizedPiece], list[MidiFingerprint]]:
    """Tokenize an untouched benchmark split (MAESTRO validation/test) and return fingerprints."""
    pieces: list[TokenizedPiece] = []
    fingerprints: list[MidiFingerprint] = []
    for entry in entries:
        tokens = tokenizer.encode_midi_file(
            entry.midi_path,
            add_bos=True,
            add_eos=True,
            style=None,
        )
        metrics, fp = analyze_tokens_and_fingerprint(tokens, tokenizer)
        tokens_u16 = np.asarray(tokens, dtype=np.uint16)
        length_tok = tokenizer.duration_ms_to_length_token(float(metrics.token_duration_ms))
        pieces.append(
            TokenizedPiece(
                entry=entry,
                tokens=tokens_u16,
                metrics=metrics,
                exact_hash=fp.exact_hash,
                length_bucket=tokenizer.token_to_name(length_tok),
            )
        )
        fingerprints.append(fp)
    return pieces, fingerprints


def apply_train_selection_caps(
    pieces: Sequence[TokenizedPiece],
    *,
    max_aria_other: int | None = None,
    target_train_tokens: int | None = None,
    seed: int = 42,
) -> tuple[list[TokenizedPiece], Counter[str]]:
    """Optionally cap Aria COMPOSER_OTHER count and/or total train tokens deterministically.

    Priority order under ``target_train_tokens``:
      1. MAESTRO train (always prioritized first)
      2. ATEPP clean performances
      3. Aria-MIDI 9 named composers
      4. Aria-MIDI COMPOSER_OTHER (deterministically shuffled by ``seed``)
    """
    drops: Counter[str] = Counter()
    working = list(pieces)

    if max_aria_other is not None:
        if max_aria_other < 0:
            raise ValueError(f"max_aria_other must be >= 0, got {max_aria_other}")
        aria_other = [
            p
            for p in working
            if p.entry.source == "aria" and p.entry.style_name == "COMPOSER_OTHER"
        ]
        if len(aria_other) > max_aria_other:
            # Prefer higher audio_score, breaking ties deterministically via seeded RNG.
            rng = random.Random(seed)
            tie_break = {p.entry.entry_id: rng.random() for p in aria_other}
            aria_other_sorted = sorted(
                aria_other,
                key=lambda p: (
                    -(p.entry.audio_score if p.entry.audio_score is not None else 0.0),
                    tie_break[p.entry.entry_id],
                ),
            )
            keep_ids = {p.entry.entry_id for p in aria_other_sorted[:max_aria_other]}
            filtered: list[TokenizedPiece] = []
            for p in working:
                if (
                    p.entry.source == "aria"
                    and p.entry.style_name == "COMPOSER_OTHER"
                    and p.entry.entry_id not in keep_ids
                ):
                    drops["cap_aria_other"] += 1
                    continue
                filtered.append(p)
            working = filtered

    if target_train_tokens is None:
        return working, drops
    if target_train_tokens <= 0:
        raise ValueError(f"target_train_tokens must be > 0, got {target_train_tokens}")

    total_tokens = sum(p.metrics.num_tokens for p in working)
    if total_tokens <= target_train_tokens:
        return working, drops

    tier_maestro = [p for p in working if p.entry.source == "maestro"]
    tier_atepp = [p for p in working if p.entry.source == "atepp"]
    tier_aria_named = [
        p
        for p in working
        if p.entry.source == "aria" and p.entry.style_name in NAMED_COMPOSER_STYLES
    ]
    tier_aria_other = [
        p
        for p in working
        if p.entry.source == "aria" and p.entry.style_name not in NAMED_COMPOSER_STYLES
    ]
    tier_other_sources = [
        p for p in working if p.entry.source not in ("maestro", "atepp", "aria")
    ]

    rng = random.Random(seed)
    rng.shuffle(tier_aria_other)

    selected: list[TokenizedPiece] = []
    accumulated = 0
    for tier in (tier_maestro, tier_atepp, tier_aria_named, tier_aria_other, tier_other_sources):
        for piece in tier:
            if accumulated >= target_train_tokens:
                drops[f"cap_target_tokens:{piece.entry.source}"] += 1
                continue
            selected.append(piece)
            accumulated += piece.metrics.num_tokens

    return selected, drops


def summarize_tokenized_split(
    split: str,
    pieces: Sequence[TokenizedPiece],
    *,
    scanned_by_source: dict[str, int] | None = None,
    drop_reasons_by_source: dict[str, Counter[str]] | None = None,
) -> dict[str, Any]:
    """Compute detailed token, duration, composer, and length-bucket statistics for a split."""
    num_seqs = len(pieces)
    lengths = [p.metrics.num_tokens for p in pieces]
    durations = [p.metrics.duration_sec for p in pieces]
    total_tokens = sum(lengths)
    total_duration_sec = sum(durations)

    complete_12k = [p for p in pieces if p.metrics.num_tokens <= COMPLETE_PIECE_MAX_TOKENS]
    complete_4k = [p for p in pieces if p.metrics.num_tokens <= SHORT_CONTEXT_MAX_TOKENS]

    length_bucket_counts: Counter[str] = Counter(p.length_bucket for p in pieces)
    length_buckets: dict[str, dict[str, Any]] = {}
    for bucket_name in LENGTH_TOKEN_NAMES:
        count = length_bucket_counts.get(bucket_name, 0)
        if count > 0 or bucket_name != "LENGTH_UNSPEC":
            length_buckets[bucket_name] = {
                "count": count,
                "ratio": round(count / num_seqs, 4) if num_seqs > 0 else 0.0,
            }

    style_counts: Counter[str] = Counter()
    style_tokens: Counter[str] = Counter()
    for p in pieces:
        style_counts[p.entry.style_name] += 1
        style_tokens[p.entry.style_name] += p.metrics.num_tokens

    composer_dist: dict[str, dict[str, Any]] = {}
    for style_name in STYLE_TOKEN_NAMES:
        cnt = style_counts.get(style_name, 0)
        toks = style_tokens.get(style_name, 0)
        if cnt > 0:
            composer_dist[style_name] = {
                "count": cnt,
                "ratio": round(cnt / num_seqs, 4) if num_seqs > 0 else 0.0,
                "tokens": toks,
                "token_ratio": round(toks / total_tokens, 4) if total_tokens > 0 else 0.0,
            }

    named_count = sum(style_counts.get(name, 0) for name in NAMED_COMPOSER_STYLES)
    named_tokens = sum(style_tokens.get(name, 0) for name in NAMED_COMPOSER_STYLES)

    sorted_lengths = sorted(lengths)
    median_tokens = (
        float(sorted_lengths[num_seqs // 2])
        if num_seqs % 2 == 1
        else (
            (sorted_lengths[num_seqs // 2 - 1] + sorted_lengths[num_seqs // 2]) / 2.0
            if num_seqs > 0
            else 0.0
        )
    )

    summary: dict[str, Any] = {
        "split": split,
        "num_sequences": num_seqs,
        "total_tokens": total_tokens,
        "avg_tokens": round(total_tokens / num_seqs, 1) if num_seqs > 0 else 0.0,
        "median_tokens": round(median_tokens, 1),
        "min_tokens": min(lengths) if lengths else 0,
        "max_tokens": max(lengths) if lengths else 0,
        "total_duration_hours": round(total_duration_sec / 3600.0, 2),
        "avg_duration_sec": round(total_duration_sec / num_seqs, 1) if num_seqs > 0 else 0.0,
        "complete_le_4096": {
            "count": len(complete_4k),
            "ratio": round(len(complete_4k) / num_seqs, 4) if num_seqs > 0 else 0.0,
        },
        "complete_le_12288": {
            "count": len(complete_12k),
            "ratio": round(len(complete_12k) / num_seqs, 4) if num_seqs > 0 else 0.0,
            "tokens": sum(p.metrics.num_tokens for p in complete_12k),
        },
        "length_buckets": length_buckets,
        "composer_distribution": composer_dist,
        "named_composer_share": {
            "count": named_count,
            "ratio": round(named_count / num_seqs, 4) if num_seqs > 0 else 0.0,
            "tokens": named_tokens,
            "token_ratio": round(named_tokens / total_tokens, 4) if total_tokens > 0 else 0.0,
        },
    }

    if scanned_by_source is not None or drop_reasons_by_source is not None:
        sources: list[str] = []
        for src in ("maestro", "atepp", "aria"):
            if (
                any(p.entry.source == src for p in pieces)
                or (scanned_by_source and src in scanned_by_source)
                or (drop_reasons_by_source and src in drop_reasons_by_source)
            ):
                sources.append(src)
        by_source: dict[str, dict[str, Any]] = {}
        for src in sources:
            src_pieces = [p for p in pieces if p.entry.source == src]
            src_tokens = sum(p.metrics.num_tokens for p in src_pieces)
            src_12k = sum(1 for p in src_pieces if p.metrics.num_tokens <= COMPLETE_PIECE_MAX_TOKENS)
            src_dur_h = sum(p.metrics.duration_sec for p in src_pieces) / 3600.0
            src_drops = dict(sorted((drop_reasons_by_source or {}).get(src, Counter()).items()))
            by_source[src] = {
                "scanned": (scanned_by_source or {}).get(src, len(src_pieces)),
                "accepted": len(src_pieces),
                "dropped": sum(src_drops.values()),
                "total_tokens": src_tokens,
                "complete_le_12288": src_12k,
                "duration_hours": round(src_dur_h, 2),
                "drop_reasons": src_drops,
            }
        summary["by_source"] = by_source

    return summary


def merge_counters(counters: Iterable[Counter[str]]) -> Counter[str]:
    """Sum multiple Counter instances into a single Counter."""
    merged: Counter[str] = Counter()
    for counter in counters:
        merged.update(counter)
    return merged

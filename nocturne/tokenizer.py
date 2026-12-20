"""Transparent solo-piano MIDI event tokenizer (v2 Duration + Style + Section + Countdown).

Token layout (default config, vocab_size = 308; legacy 305 without countdowns, 300 without sections):
  - Special tokens (3): PAD=0, BOS=1, EOS=2
  - Style / Composer control tokens (11): STYLE_UNCOND, COMPOSER_CHOPIN,
    COMPOSER_LISZT, COMPOSER_DEBUSSY, COMPOSER_RACHMANINOFF, COMPOSER_BEETHOVEN,
    COMPOSER_BACH, COMPOSER_SCHUBERT, COMPOSER_SCHUMANN, COMPOSER_MOZART,
    COMPOSER_OTHER
  - NOTE_ON (88): MIDI pitches 21..108 (A0..C8)
  - DURATION (64): strictly increasing non-linear bins covering 20ms..4000ms
  - VELOCITY (32): quantized dynamics bins covering MIDI velocity 1..127
  - TIME_SHIFT (100): 10ms..1000ms in 10ms steps
  - PEDAL (2): PEDAL_OFF, PEDAL_ON for sustain pedal (CC64)
  - Section / Progress control tokens (5, appended at IDs 300..304):
    SECTION_UNSPEC, SECTION_OPENING, SECTION_DEVELOPMENT, SECTION_RECAP,
    SECTION_ENDING (preserving IDs 0..299 bit-identically for warm-start)
  - Conductor Countdown cues (3, appended at IDs 305..307):
    COUNTDOWN_30S, COUNTDOWN_15S, COUNTDOWN_5S (preserving IDs 0..304
    bit-identically for zero-re-tokenization warm-start)
  - Optional static global Length-bucket control tokens (5, appended after
    countdown/section/pedal when include_length_tokens=True):
    LENGTH_UNSPEC, LENGTH_SHORT (<3m), LENGTH_MEDIUM (3-6m), LENGTH_LONG (6-10m),
    LENGTH_EPIC (>=10m)
  - Optional forward Elapsed musical clock tokens (20, appended after LENGTH_*
    when include_elapsed_tokens=True):
    ELAPSED_30S, ELAPSED_60S, ..., ELAPSED_600S (every 30s from piece start)
"""

from __future__ import annotations

import heapq
import re
import unicodedata
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mido

TOKENIZER_VERSION = "v2"
PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108
SUSTAIN_CC = 64

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
NUM_SPECIAL_TOKENS = 3

STYLE_TOKEN_NAMES: tuple[str, ...] = (
    "STYLE_UNCOND",
    "COMPOSER_CHOPIN",
    "COMPOSER_LISZT",
    "COMPOSER_DEBUSSY",
    "COMPOSER_RACHMANINOFF",
    "COMPOSER_BEETHOVEN",
    "COMPOSER_BACH",
    "COMPOSER_SCHUBERT",
    "COMPOSER_SCHUMANN",
    "COMPOSER_MOZART",
    "COMPOSER_OTHER",
)
STYLE_TOKEN_OFFSET = NUM_SPECIAL_TOKENS
STYLE_UNCOND_TOKEN_ID = STYLE_TOKEN_OFFSET
_STYLE_NAME_TO_ID: dict[str, int] = {
    name: STYLE_TOKEN_OFFSET + idx for idx, name in enumerate(STYLE_TOKEN_NAMES)
}
_STYLE_ALIAS_TO_NAME: dict[str, str] = {
    name.lower(): name for name in STYLE_TOKEN_NAMES
}
_STYLE_ALIAS_TO_NAME.update(
    {
        "uncond": "STYLE_UNCOND",
        "unconditional": "STYLE_UNCOND",
        "other": "COMPOSER_OTHER",
    }
)
_COMPOSER_KEYWORD_TO_STYLE: dict[str, str] = {
    "chopin": "COMPOSER_CHOPIN",
    "liszt": "COMPOSER_LISZT",
    "debussy": "COMPOSER_DEBUSSY",
    "rachmaninoff": "COMPOSER_RACHMANINOFF",
    "rachmaninov": "COMPOSER_RACHMANINOFF",
    "beethoven": "COMPOSER_BEETHOVEN",
    "bach": "COMPOSER_BACH",
    "schubert": "COMPOSER_SCHUBERT",
    "schumann": "COMPOSER_SCHUMANN",
    "mozart": "COMPOSER_MOZART",
}
_WORD_RE = re.compile(r"[a-z]+")

SECTION_TOKEN_NAMES: tuple[str, ...] = (
    "SECTION_UNSPEC",
    "SECTION_OPENING",
    "SECTION_DEVELOPMENT",
    "SECTION_RECAP",
    "SECTION_ENDING",
)
COUNTDOWN_THRESHOLDS_MS: tuple[tuple[str, int], ...] = (
    ("COUNTDOWN_30S", 30_000),
    ("COUNTDOWN_15S", 15_000),
    ("COUNTDOWN_5S", 5_000),
)
COUNTDOWN_TOKEN_NAMES: tuple[str, ...] = tuple(name for name, _ in COUNTDOWN_THRESHOLDS_MS)
LENGTH_TOKEN_NAMES: tuple[str, ...] = (
    "LENGTH_UNSPEC",
    "LENGTH_SHORT",
    "LENGTH_MEDIUM",
    "LENGTH_LONG",
    "LENGTH_EPIC",
)
# Global piece duration bucket upper bounds in milliseconds: <3m, 3-6m, 6-10m, >=10m.
LENGTH_BUCKET_BOUNDS_MS: tuple[tuple[str, int], ...] = (
    ("LENGTH_SHORT", 180_000),
    ("LENGTH_MEDIUM", 360_000),
    ("LENGTH_LONG", 600_000),
)
ELAPSED_STEP_MS = 30_000
ELAPSED_NUM_BUCKETS = 20
ELAPSED_THRESHOLDS_MS: tuple[tuple[str, int], ...] = tuple(
    (f"ELAPSED_{(idx + 1) * 30}S", (idx + 1) * ELAPSED_STEP_MS)
    for idx in range(ELAPSED_NUM_BUCKETS)
)
ELAPSED_TOKEN_NAMES: tuple[str, ...] = tuple(name for name, _ in ELAPSED_THRESHOLDS_MS)
_LENGTH_ALIAS_TO_NAME: dict[str, str] = {name.lower(): name for name in LENGTH_TOKEN_NAMES}
_LENGTH_ALIAS_TO_NAME.update(
    {
        "unspec": "LENGTH_UNSPEC",
        "unspecified": "LENGTH_UNSPEC",
        "none": "LENGTH_UNSPEC",
        "short": "LENGTH_SHORT",
        "medium": "LENGTH_MEDIUM",
        "mid": "LENGTH_MEDIUM",
        "long": "LENGTH_LONG",
        "epic": "LENGTH_EPIC",
        "extended": "LENGTH_EPIC",
    }
)


def resolve_length_name(length: str | None) -> str:
    """Resolve a length bucket name or short alias to its canonical LENGTH_* token name."""
    if length is None:
        return "LENGTH_UNSPEC"
    normalized = _normalize_ascii_lower(length)
    if not normalized:
        return "LENGTH_UNSPEC"
    resolved = _LENGTH_ALIAS_TO_NAME.get(normalized)
    if resolved is None:
        raise ValueError(
            f"Unknown length '{length}'; expected one of unspec, short, medium, long, epic"
        )
    return resolved


_SECTION_ALIAS_TO_NAME: dict[str, str] = {
    name.lower(): name for name in SECTION_TOKEN_NAMES
}
_SECTION_ALIAS_TO_NAME.update(
    {
        "unspec": "SECTION_UNSPEC",
        "unspecified": "SECTION_UNSPEC",
        "none": "SECTION_UNSPEC",
        "opening": "SECTION_OPENING",
        "intro": "SECTION_OPENING",
        "beginning": "SECTION_OPENING",
        "development": "SECTION_DEVELOPMENT",
        "dev": "SECTION_DEVELOPMENT",
        "middle": "SECTION_DEVELOPMENT",
        "recap": "SECTION_RECAP",
        "recapitulation": "SECTION_RECAP",
        "ending": "SECTION_ENDING",
        "coda": "SECTION_ENDING",
        "outro": "SECTION_ENDING",
        "finale": "SECTION_ENDING",
    }
)


def resolve_section_name(section: str | None) -> str:
    """Resolve a section name or short alias to its canonical SECTION_* token name."""
    if section is None:
        return "SECTION_UNSPEC"
    normalized = _normalize_ascii_lower(section)
    if not normalized:
        return "SECTION_UNSPEC"
    resolved = _SECTION_ALIAS_TO_NAME.get(normalized)
    if resolved is None:
        raise ValueError(
            f"Unknown section '{section}'; expected one of "
            "unspec, opening, development, recap, ending"
        )
    return resolved

# 120 BPM (500,000 us/beat) with 500 ticks/beat gives exactly 1 tick per millisecond.
MIDI_TEMPO_US_PER_BEAT = 500_000
MIDI_TICKS_PER_BEAT = 500


def _normalize_ascii_lower(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii")
    return ascii_only.strip().lower()


def composer_to_style_name(composer: str | None) -> str:
    """Map a MAESTRO canonical_composer string (or style alias) to a canonical style token name.

    Returns ``STYLE_UNCOND`` for ``None`` or blank strings, maps exact style token names
    and short aliases directly, checks slash-delimited composer/arranger credits in order
    using whole-word matching, and falls back to ``COMPOSER_OTHER`` for unrecognized names.
    """
    if composer is None:
        return "STYLE_UNCOND"
    normalized = _normalize_ascii_lower(composer)
    if not normalized:
        return "STYLE_UNCOND"
    if normalized in _STYLE_ALIAS_TO_NAME:
        return _STYLE_ALIAS_TO_NAME[normalized]

    for segment in normalized.split("/"):
        for word in _WORD_RE.findall(segment):
            style_name = _COMPOSER_KEYWORD_TO_STYLE.get(word)
            if style_name is not None:
                return style_name
    return "COMPOSER_OTHER"


def composer_to_style_token(composer: str | None) -> int:
    """Map a MAESTRO canonical_composer string (or style alias) to its style token ID."""
    return _STYLE_NAME_TO_ID[composer_to_style_name(composer)]


def _build_duration_bins_ms(
    num_bins: int,
    min_ms: int,
    max_ms: int,
    step_ms: int,
) -> tuple[int, ...]:
    """Build strictly increasing non-linear duration bins in [min_ms, max_ms].

    Starts with fine ``step_ms`` granularity at short durations and transitions smoothly
    to logarithmic spacing up to ``max_ms``.
    """
    grid = (
        step_ms
        if (
            min_ms % step_ms == 0
            and max_ms % step_ms == 0
            and min_ms + (num_bins - 1) * step_ms <= max_ms
        )
        else 1
    )
    bins = [min_ms]
    for idx in range(1, num_bins - 1):
        prev = bins[-1]
        remaining_steps = num_bins - idx
        target = prev * ((max_ms / prev) ** (1.0 / remaining_steps))
        snapped = round(target / grid) * grid
        lower_bound = prev + grid
        upper_bound = max_ms - (remaining_steps - 1) * grid
        bins.append(max(lower_bound, min(upper_bound, snapped)))
    bins.append(max_ms)
    return tuple(bins)


@dataclass(frozen=True)
class TokenizerConfig:
    """Serializable configuration for v2 Duration-based PianoTokenizer."""

    version: str = TOKENIZER_VERSION
    min_pitch: int = PIANO_MIN_PITCH
    max_pitch: int = PIANO_MAX_PITCH
    num_duration_bins: int = 64
    min_duration_ms: int = 20
    max_duration_ms: int = 4000
    default_duration_ms: int = 250
    num_velocity_bins: int = 32
    time_step_ms: int = 10
    max_time_shift_ms: int = 1000
    sustain_threshold: int = 64
    include_section_tokens: bool = True
    include_countdown_tokens: bool = True
    include_length_tokens: bool = False
    include_elapsed_tokens: bool = False

    def __post_init__(self) -> None:
        if self.version != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version '{self.version}'; expected '{TOKENIZER_VERSION}'"
            )
        if self.include_countdown_tokens and not self.include_section_tokens:
            raise ValueError("include_countdown_tokens=True requires include_section_tokens=True")
        if not (0 <= self.min_pitch <= self.max_pitch <= 127):
            raise ValueError(f"Invalid pitch range: {self.min_pitch}..{self.max_pitch}")
        if self.num_duration_bins < 2:
            raise ValueError(f"num_duration_bins must be >= 2, got {self.num_duration_bins}")
        if self.min_duration_ms < 1:
            raise ValueError(f"min_duration_ms must be >= 1, got {self.min_duration_ms}")
        if self.max_duration_ms < self.min_duration_ms + self.num_duration_bins - 1:
            raise ValueError(
                "max_duration_ms must be >= min_duration_ms + num_duration_bins - 1"
            )
        if not (self.min_duration_ms <= self.default_duration_ms <= self.max_duration_ms):
            raise ValueError(
                f"default_duration_ms ({self.default_duration_ms}) must be in "
                f"[{self.min_duration_ms}, {self.max_duration_ms}]"
            )
        if self.num_velocity_bins < 1 or self.num_velocity_bins > 127:
            raise ValueError(f"num_velocity_bins must be in 1..127, got {self.num_velocity_bins}")
        if self.time_step_ms < 1:
            raise ValueError(f"time_step_ms must be >= 1, got {self.time_step_ms}")
        if self.max_time_shift_ms < self.time_step_ms:
            raise ValueError("max_time_shift_ms must be >= time_step_ms")
        if self.max_time_shift_ms % self.time_step_ms != 0:
            raise ValueError("max_time_shift_ms must be a multiple of time_step_ms")
        if not (1 <= self.sustain_threshold <= 127):
            raise ValueError(f"sustain_threshold must be in 1..127, got {self.sustain_threshold}")

    @property
    def num_styles(self) -> int:
        return len(STYLE_TOKEN_NAMES)

    @property
    def num_pitches(self) -> int:
        return self.max_pitch - self.min_pitch + 1

    @property
    def num_time_shifts(self) -> int:
        return self.max_time_shift_ms // self.time_step_ms

    @property
    def num_sections(self) -> int:
        return len(SECTION_TOKEN_NAMES) if self.include_section_tokens else 0

    @property
    def num_countdowns(self) -> int:
        return len(COUNTDOWN_TOKEN_NAMES) if self.include_countdown_tokens else 0

    @property
    def num_lengths(self) -> int:
        return len(LENGTH_TOKEN_NAMES) if self.include_length_tokens else 0

    @property
    def num_elapsed(self) -> int:
        return len(ELAPSED_TOKEN_NAMES) if self.include_elapsed_tokens else 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TokenizerConfig:
        version = payload.get("version", TOKENIZER_VERSION)
        if version != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version '{version}'; expected '{TOKENIZER_VERSION}'"
            )
        data = dict(payload)
        # Legacy manifests/checkpoints omit newer optional control-token flags.
        data.setdefault("include_section_tokens", False)
        data.setdefault("include_countdown_tokens", False)
        data.setdefault("include_length_tokens", False)
        data.setdefault("include_elapsed_tokens", False)
        return cls(**data)


class PianoTokenizer:
    """Deterministic, inspectable v2 Duration-based MIDI tokenizer for 88-key solo piano."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()

        self.pad_id = PAD_TOKEN_ID
        self.bos_id = BOS_TOKEN_ID
        self.eos_id = EOS_TOKEN_ID

        self.style_offset = STYLE_TOKEN_OFFSET
        self.style_uncond_id = STYLE_UNCOND_TOKEN_ID
        self.note_on_offset = self.style_offset + self.config.num_styles
        self.duration_offset = self.note_on_offset + self.config.num_pitches
        self.velocity_offset = self.duration_offset + self.config.num_duration_bins
        self.time_shift_offset = self.velocity_offset + self.config.num_velocity_bins
        self.pedal_off_id = self.time_shift_offset + self.config.num_time_shifts
        self.pedal_on_id = self.pedal_off_id + 1
        self.section_offset = self.pedal_on_id + 1
        self.has_section_tokens = self.config.include_section_tokens
        if self.has_section_tokens:
            self.section_unspec_id: int | None = self.section_offset
            self.section_opening_id: int | None = self.section_offset + 1
            self.section_development_id: int | None = self.section_offset + 2
            self.section_recap_id: int | None = self.section_offset + 3
            self.section_ending_id: int | None = self.section_offset + 4
        else:
            self.section_unspec_id = None
            self.section_opening_id = None
            self.section_development_id = None
            self.section_recap_id = None
            self.section_ending_id = None
        self.countdown_offset = self.section_offset + self.config.num_sections
        self.has_countdown_tokens = self.config.include_countdown_tokens
        if self.has_countdown_tokens:
            self.countdown_30s_id: int | None = self.countdown_offset
            self.countdown_15s_id: int | None = self.countdown_offset + 1
            self.countdown_5s_id: int | None = self.countdown_offset + 2
            self.countdown_schedule_ms: tuple[tuple[int, int], ...] = tuple(
                (self.countdown_offset + idx, thresh_ms)
                for idx, (_, thresh_ms) in enumerate(COUNTDOWN_THRESHOLDS_MS)
            )
        else:
            self.countdown_30s_id = None
            self.countdown_15s_id = None
            self.countdown_5s_id = None
            self.countdown_schedule_ms = ()
        self.length_offset = self.countdown_offset + self.config.num_countdowns
        self.has_length_tokens = self.config.include_length_tokens
        if self.has_length_tokens:
            self.length_unspec_id: int | None = self.length_offset
            self.length_short_id: int | None = self.length_offset + 1
            self.length_medium_id: int | None = self.length_offset + 2
            self.length_long_id: int | None = self.length_offset + 3
            self.length_epic_id: int | None = self.length_offset + 4
        else:
            self.length_unspec_id = None
            self.length_short_id = None
            self.length_medium_id = None
            self.length_long_id = None
            self.length_epic_id = None
        self.elapsed_offset = self.length_offset + self.config.num_lengths
        self.has_elapsed_tokens = self.config.include_elapsed_tokens
        if self.has_elapsed_tokens:
            self.elapsed_schedule_ms: tuple[tuple[int, int], ...] = tuple(
                (self.elapsed_offset + idx, thresh_ms)
                for idx, (_, thresh_ms) in enumerate(ELAPSED_THRESHOLDS_MS)
            )
        else:
            self.elapsed_schedule_ms = ()
        self.vocab_size = self.elapsed_offset + self.config.num_elapsed

        self._duration_bins_ms = _build_duration_bins_ms(
            num_bins=self.config.num_duration_bins,
            min_ms=self.config.min_duration_ms,
            max_ms=self.config.max_duration_ms,
            step_ms=self.config.time_step_ms,
        )
        self._id_to_name = self._build_token_names()
        self._name_to_id = {name: idx for idx, name in enumerate(self._id_to_name)}

    @property
    def duration_bins_ms(self) -> tuple[int, ...]:
        """Strictly increasing duration bin centers in milliseconds."""
        return self._duration_bins_ms

    def _build_token_names(self) -> list[str]:
        names = ["PAD", "BOS", "EOS", *STYLE_TOKEN_NAMES]
        for pitch in range(self.config.min_pitch, self.config.max_pitch + 1):
            names.append(f"NOTE_ON_{pitch}")
        for duration_ms in self._duration_bins_ms:
            names.append(f"DURATION_{duration_ms}ms")
        for vel_bin in range(self.config.num_velocity_bins):
            names.append(f"VELOCITY_{vel_bin}")
        for step in range(1, self.config.num_time_shifts + 1):
            names.append(f"TIME_SHIFT_{step * self.config.time_step_ms}ms")
        names.extend(["PEDAL_OFF", "PEDAL_ON"])
        if self.has_section_tokens:
            names.extend(SECTION_TOKEN_NAMES)
        if self.has_countdown_tokens:
            names.extend(COUNTDOWN_TOKEN_NAMES)
        if self.has_length_tokens:
            names.extend(LENGTH_TOKEN_NAMES)
        if self.has_elapsed_tokens:
            names.extend(ELAPSED_TOKEN_NAMES)
        return names

    def token_to_name(self, token_id: int) -> str:
        """Return a human-readable event name for a token ID."""
        if not (0 <= token_id < self.vocab_size):
            raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")
        return self._id_to_name[token_id]

    def name_to_token(self, name: str) -> int:
        """Return the token ID for an event name."""
        if name not in self._name_to_id:
            raise KeyError(f"Unknown token name: {name}")
        return self._name_to_id[name]

    def composer_to_style_name(self, composer: str | None) -> str:
        """Map a composer name or style alias to its canonical style token name."""
        return composer_to_style_name(composer)

    def composer_to_style_token(self, composer: str | None) -> int:
        """Map a composer name or style alias to its style token ID."""
        return self._name_to_id[composer_to_style_name(composer)]

    def is_style_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a style/composer control token."""
        return self.style_offset <= token_id < self.note_on_offset

    def is_note_on_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a NOTE_ON token."""
        return self.note_on_offset <= token_id < self.duration_offset

    def is_duration_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a DURATION token."""
        return self.duration_offset <= token_id < self.velocity_offset

    def is_velocity_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a VELOCITY token."""
        return self.velocity_offset <= token_id < self.time_shift_offset

    def is_time_shift_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a TIME_SHIFT token."""
        return self.time_shift_offset <= token_id < self.pedal_off_id

    def is_pedal_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a sustain pedal token."""
        return token_id in (self.pedal_off_id, self.pedal_on_id)

    def is_section_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a musical-form section/progress token."""
        return self.has_section_tokens and (
            self.section_offset <= token_id < self.section_offset + len(SECTION_TOKEN_NAMES)
        )

    def is_countdown_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is an inline conductor countdown cue token."""
        return self.has_countdown_tokens and (
            self.countdown_offset <= token_id < self.countdown_offset + len(COUNTDOWN_TOKEN_NAMES)
        )

    def is_length_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a static global piece-length bucket token."""
        return self.has_length_tokens and (
            self.length_offset <= token_id < self.length_offset + len(LENGTH_TOKEN_NAMES)
        )

    def is_elapsed_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a forward elapsed musical clock token."""
        return self.has_elapsed_tokens and (
            self.elapsed_offset <= token_id < self.elapsed_offset + len(ELAPSED_TOKEN_NAMES)
        )

    def length_to_name(self, length: str | None) -> str:
        """Resolve a length bucket alias to its canonical LENGTH_* token name."""
        return resolve_length_name(length)

    def length_to_token(self, length: str | None) -> int:
        """Resolve a length bucket alias to its token ID (requires include_length_tokens=True)."""
        if not self.has_length_tokens:
            raise ValueError("Tokenizer does not include LENGTH_* tokens")
        return self._name_to_id[resolve_length_name(length)]

    def duration_ms_to_length_token(self, duration_ms: float) -> int:
        """Map a piece's total duration in milliseconds to its static LENGTH_* bucket token ID."""
        if not self.has_length_tokens:
            raise ValueError("Tokenizer does not include LENGTH_* tokens")
        if duration_ms <= 0.0:
            assert self.length_unspec_id is not None
            return self.length_unspec_id
        for bucket_name, upper_ms in LENGTH_BUCKET_BOUNDS_MS:
            if duration_ms < upper_ms:
                return self._name_to_id[bucket_name]
        assert self.length_epic_id is not None
        return self.length_epic_id

    def section_to_name(self, section: str | None) -> str:
        """Resolve a section alias to its canonical SECTION_* token name."""
        return resolve_section_name(section)

    def section_to_token(self, section: str | None) -> int:
        """Resolve a section alias to its token ID (requires include_section_tokens=True)."""
        if not self.has_section_tokens:
            raise ValueError("Tokenizer does not include SECTION_* tokens")
        return self._name_to_id[resolve_section_name(section)]

    def section_token_for_window(
        self,
        start: int,
        window_end: int,
        seq_len: int,
        *,
        eos_anchored: bool = False,
    ) -> int:
        """Assign the relative-progress SECTION_* token ID for a window within a piece."""
        if not self.has_section_tokens:
            raise ValueError("Tokenizer does not include SECTION_* tokens")
        assert (
            self.section_unspec_id is not None
            and self.section_opening_id is not None
            and self.section_development_id is not None
            and self.section_recap_id is not None
            and self.section_ending_id is not None
        )
        if eos_anchored:
            return self.section_ending_id
        if seq_len <= 0:
            return self.section_unspec_id
        if window_end >= seq_len and start > 0:
            return self.section_ending_id
        if start == 0 and window_end >= seq_len:
            return self.section_opening_id
        midpoint_progress = (start + 0.5 * (window_end - start)) / float(seq_len)
        if midpoint_progress < 0.25:
            return self.section_opening_id
        if midpoint_progress < 0.60:
            return self.section_development_id
        if midpoint_progress < 0.85:
            return self.section_recap_id
        return self.section_ending_id

    def duration_ms_to_bin(self, duration_ms: float) -> int:
        """Quantize a note duration in milliseconds to the nearest non-linear duration bin."""
        bins = self._duration_bins_ms
        if duration_ms <= bins[0]:
            return 0
        if duration_ms >= bins[-1]:
            return len(bins) - 1
        idx = bisect_left(bins, duration_ms)
        if bins[idx] == duration_ms:
            return idx
        lower = bins[idx - 1]
        upper = bins[idx]
        return idx - 1 if (duration_ms - lower) <= (upper - duration_ms) else idx

    def bin_to_duration_ms(self, duration_bin: int) -> int:
        """Map a duration bin index back to its representative duration in milliseconds."""
        if not (0 <= duration_bin < self.config.num_duration_bins):
            raise ValueError(
                f"Duration bin {duration_bin} out of range [0, {self.config.num_duration_bins})"
            )
        return self._duration_bins_ms[duration_bin]

    def velocity_to_bin(self, velocity: int) -> int:
        """Quantize a MIDI note-on velocity (1..127) to a bin index."""
        clamped = max(1, min(127, int(velocity)))
        scaled = (clamped - 1) * self.config.num_velocity_bins // 127
        return min(self.config.num_velocity_bins - 1, scaled)

    def bin_to_velocity(self, velocity_bin: int) -> int:
        """Map a velocity bin index back to its representative MIDI velocity (1..127)."""
        if not (0 <= velocity_bin < self.config.num_velocity_bins):
            raise ValueError(
                f"Velocity bin {velocity_bin} out of range [0, {self.config.num_velocity_bins})"
            )
        bin_width = 127.0 / self.config.num_velocity_bins
        velocity = round((velocity_bin + 0.5) * bin_width)
        return max(1, min(127, velocity))

    def _append_time_shift(self, tokens: list[int], delta_steps: int) -> None:
        max_steps = self.config.num_time_shifts
        remaining = delta_steps
        while remaining > 0:
            chunk = min(remaining, max_steps)
            tokens.append(self.time_shift_offset + chunk - 1)
            remaining -= chunk

    def encode_midi(
        self,
        midi: mido.MidiFile,
        add_bos: bool = True,
        add_eos: bool = True,
        style: str | None = None,
    ) -> list[int]:
        """Convert an in-memory mido.MidiFile into a deterministic v2 token ID sequence.

        Notes are paired from MIDI note-on/note-off intervals into canonical
        ``(optional TIME_SHIFT, optional VELOCITY, NOTE_ON, DURATION)`` events.
        When ``style`` is provided, its style token is emitted immediately after BOS
        (or at index 0 when ``add_bos=False``); when ``style`` is ``None``, no style
        token is emitted so datasets can inject or drop style prefixes dynamically.
        """
        # Timeline events:
        #   pedal: (step, 0, event_seq, pedal_state, 0)
        #   note:  (step, 1, pitch, event_seq, velocity, duration_bin)
        pedal_events: list[tuple[int, int, int]] = []
        note_events: list[tuple[int, int, int, int, int]] = []
        active_notes: dict[int, tuple[float, int, int, int]] = {}

        abs_time_sec = 0.0
        event_seq = 0
        min_pitch = self.config.min_pitch
        max_pitch = self.config.max_pitch
        step_ms = self.config.time_step_ms

        for msg in midi:
            abs_time_sec += float(msg.time)
            if msg.is_meta:
                continue

            abs_time_ms = abs_time_sec * 1000.0
            step = round(abs_time_ms / step_ms)

            if msg.type == "note_on":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                pitch = int(msg.note)
                velocity = int(msg.velocity)
                if velocity == 0:
                    active = active_notes.pop(pitch, None)
                    if active is not None:
                        onset_ms, onset_step, onset_vel, onset_seq = active
                        dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                        note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                else:
                    existing = active_notes.get(pitch)
                    if existing is not None:
                        onset_ms, onset_step, onset_vel, onset_seq = existing
                        if abs_time_ms > onset_ms:
                            dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                            note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                            active_notes[pitch] = (abs_time_ms, step, velocity, event_seq)
                        else:
                            # Exact simultaneous duplicate note_on on the same pitch.
                            active_notes[pitch] = (
                                onset_ms,
                                onset_step,
                                max(onset_vel, velocity),
                                onset_seq,
                            )
                    else:
                        active_notes[pitch] = (abs_time_ms, step, velocity, event_seq)
                event_seq += 1
            elif msg.type == "note_off":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                pitch = int(msg.note)
                active = active_notes.pop(pitch, None)
                if active is not None:
                    onset_ms, onset_step, onset_vel, onset_seq = active
                    dur_bin = self.duration_ms_to_bin(abs_time_ms - onset_ms)
                    note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))
                event_seq += 1
            elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
                pedal_state = 1 if msg.value >= self.config.sustain_threshold else 0
                pedal_events.append((step, event_seq, pedal_state))
                event_seq += 1

        # Close any unclosed notes at EOF cleanly.
        eof_ms = abs_time_sec * 1000.0
        for pitch, (onset_ms, onset_step, onset_vel, onset_seq) in active_notes.items():
            raw_duration = eof_ms - onset_ms
            effective_duration = (
                raw_duration if raw_duration > 0.0 else float(self.config.default_duration_ms)
            )
            dur_bin = self.duration_ms_to_bin(effective_duration)
            note_events.append((onset_step, pitch, onset_seq, onset_vel, dur_bin))

        # Canonical order at identical onset step: pedal (0) -> note (1, sorted by pitch).
        timeline: list[tuple[int, int, int, int, int, int]] = []
        for step, seq, pedal_state in pedal_events:
            timeline.append((step, 0, seq, seq, pedal_state, 0))
        for step, pitch, seq, velocity, dur_bin in note_events:
            timeline.append((step, 1, pitch, seq, velocity, dur_bin))
        timeline.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        tokens: list[int] = [self.bos_id] if add_bos else []
        if style is not None:
            tokens.append(self.composer_to_style_token(style))

        current_step = 0
        current_velocity_bin: int | None = None
        sustain_pedal_on = False

        for step, event_kind, pitch_or_seq, _, value, dur_bin in timeline:
            if event_kind == 0:
                new_pedal_on = bool(value)
                if new_pedal_on == sustain_pedal_on:
                    continue
                if step > current_step:
                    self._append_time_shift(tokens, step - current_step)
                    current_step = step
                tokens.append(self.pedal_on_id if new_pedal_on else self.pedal_off_id)
                sustain_pedal_on = new_pedal_on
                continue

            if step > current_step:
                self._append_time_shift(tokens, step - current_step)
                current_step = step

            vel_bin = self.velocity_to_bin(value)
            if vel_bin != current_velocity_bin:
                tokens.append(self.velocity_offset + vel_bin)
                current_velocity_bin = vel_bin

            pitch_index = pitch_or_seq - min_pitch
            tokens.append(self.note_on_offset + pitch_index)
            tokens.append(self.duration_offset + dur_bin)

        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def encode_midi_file(
        self,
        midi_path: str | Path,
        add_bos: bool = True,
        add_eos: bool = True,
        style: str | None = None,
    ) -> list[int]:
        """Load a MIDI file from disk and encode it to v2 token IDs."""
        midi = mido.MidiFile(str(midi_path))
        return self.encode_midi(midi, add_bos=add_bos, add_eos=add_eos, style=style)

    def decode_to_midi(self, token_ids: Sequence[int]) -> mido.MidiFile:
        """Decode a v2 token ID sequence into a playable Acoustic Grand Piano MidiFile.

        Schedules exact ``note_off`` ticks from ``DURATION`` tokens, prevents overlapping
        same-pitch stuck notes, gracefully handles malformed/unpaired ``NOTE_ON`` (using
        ``default_duration_ms``) or stray ``DURATION`` tokens, ignores PAD/BOS/style tokens,
        and stops on EOS.
        """
        midi = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
        track = mido.MidiTrack()
        midi.tracks.append(track)

        track.append(mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US_PER_BEAT, time=0))
        track.append(mido.Message("program_change", program=0, time=0))

        step_ticks = self.config.time_step_ms  # 1 tick == 1 ms at 120 BPM, 500 ticks/beat
        default_duration_ticks = self.config.default_duration_ms
        current_tick = 0
        last_emitted_tick = 0
        current_velocity = self.bin_to_velocity(self.config.num_velocity_bins // 2)
        sustain_pedal_on = False

        # Active notes map pitch -> generation note_id; off_heap stores (end_tick, pitch, note_id).
        active_note_id: dict[int, int] = {}
        off_heap: list[tuple[int, int, int]] = []
        next_note_id = 0
        pending_note: tuple[int, int, int] | None = None  # (onset_tick, pitch, velocity)

        def emit(msg: mido.Message, event_tick: int) -> None:
            nonlocal last_emitted_tick
            delta = event_tick - last_emitted_tick
            track.append(msg.copy(time=delta))
            last_emitted_tick = event_tick

        def flush_due_note_offs(up_to_tick: int) -> None:
            while off_heap and off_heap[0][0] <= up_to_tick:
                end_tick, pitch, note_id = heapq.heappop(off_heap)
                if active_note_id.get(pitch) != note_id:
                    continue
                emit(mido.Message("note_off", note=pitch, velocity=0, time=0), end_tick)
                del active_note_id[pitch]

        def flush_pending_note(duration_ticks: int) -> None:
            nonlocal pending_note, next_note_id
            if pending_note is None:
                return
            onset_tick, pitch, velocity = pending_note
            pending_note = None

            flush_due_note_offs(onset_tick)
            if pitch in active_note_id:
                emit(mido.Message("note_off", note=pitch, velocity=0, time=0), onset_tick)
                del active_note_id[pitch]

            emit(mido.Message("note_on", note=pitch, velocity=velocity, time=0), onset_tick)
            note_id = next_note_id
            next_note_id += 1
            end_tick = onset_tick + duration_ticks
            active_note_id[pitch] = note_id
            heapq.heappush(off_heap, (end_tick, pitch, note_id))

        for raw_token in token_ids:
            token_id = int(raw_token)
            if not (0 <= token_id < self.vocab_size):
                raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")

            if self.is_countdown_token(token_id) or self.is_elapsed_token(token_id):
                continue

            if self.is_duration_token(token_id):
                if pending_note is not None:
                    duration_ticks = self.bin_to_duration_ms(token_id - self.duration_offset)
                    flush_pending_note(duration_ticks)
                continue

            # Any non-DURATION token finalizes an unpaired NOTE_ON with default duration.
            if pending_note is not None:
                flush_pending_note(default_duration_ticks)

            if (
                token_id in (self.pad_id, self.bos_id)
                or self.is_style_token(token_id)
                or self.is_section_token(token_id)
                or self.is_length_token(token_id)
            ):
                continue
            if token_id == self.eos_id:
                break

            if self.is_note_on_token(token_id):
                pitch = self.config.min_pitch + (token_id - self.note_on_offset)
                pending_note = (current_tick, pitch, current_velocity)
            elif self.is_velocity_token(token_id):
                vel_bin = token_id - self.velocity_offset
                current_velocity = self.bin_to_velocity(vel_bin)
            elif self.is_time_shift_token(token_id):
                shift_steps = (token_id - self.time_shift_offset) + 1
                current_tick += shift_steps * step_ticks
            elif token_id == self.pedal_off_id and sustain_pedal_on:
                flush_due_note_offs(current_tick)
                emit(
                    mido.Message("control_change", control=SUSTAIN_CC, value=0, time=0),
                    current_tick,
                )
                sustain_pedal_on = False
            elif token_id == self.pedal_on_id and not sustain_pedal_on:
                flush_due_note_offs(current_tick)
                emit(
                    mido.Message("control_change", control=SUSTAIN_CC, value=127, time=0),
                    current_tick,
                )
                sustain_pedal_on = True

        # Flush any trailing unpaired NOTE_ON, then let all active notes finish cleanly.
        if pending_note is not None:
            flush_pending_note(default_duration_ticks)

        while off_heap:
            end_tick, pitch, note_id = heapq.heappop(off_heap)
            if active_note_id.get(pitch) != note_id:
                continue
            emit(mido.Message("note_off", note=pitch, velocity=0, time=0), end_tick)
            del active_note_id[pitch]

        final_tick = max(last_emitted_tick, current_tick)
        if sustain_pedal_on:
            emit(
                mido.Message("control_change", control=SUSTAIN_CC, value=0, time=0),
                final_tick,
            )

        track.append(mido.MetaMessage("end_of_track", time=final_tick - last_emitted_tick))
        return midi

    def decode_to_file(self, token_ids: Sequence[int], output_path: str | Path) -> Path:
        """Decode a token sequence and save it as a .mid file."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        midi = self.decode_to_midi(token_ids)
        midi.save(str(dest))
        return dest

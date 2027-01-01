"""Objective symbolic MIDI quality diagnostics for solo-piano evaluation.

Single concern owner for inspecting MIDI files and batches to compute musical
and structural metrics (note density, silence ratios/gaps, pitch range,
pitch-class entropy, Krumhansl-Schmuckler key estimation and segmented tonal
timelines, polyphony, sustain pedal rate, and degenerate loop flags).
Decoupled from model generation and audio rendering.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mido
import numpy as np

if TYPE_CHECKING:
    from nocturne.tokenizer import PianoTokenizer

SUSTAIN_CC = 64
MIDI_EXTENSIONS: frozenset[str] = frozenset({".mid", ".midi"})

# Krumhansl-Schmuckler tonal hierarchy profiles (Krumhansl, 1990).
KS_MAJOR_PROFILE: np.ndarray = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
KS_MINOR_PROFILE: np.ndarray = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)
MAJOR_KEY_NAMES: tuple[str, ...] = (
    "C",
    "Db",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
MINOR_KEY_NAMES: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "G#",
    "A",
    "Bb",
    "B",
)
DEFAULT_KS_MIN_NOTES = 4
DEFAULT_KS_MAX_NOTE_WEIGHT_SEC = 1.5
DEFAULT_TIMELINE_SEGMENT_SEC = 30.0
DEFAULT_ONSET_CLUSTER_SEC = 0.040
ONSET_CLUSTER_EPS_SEC = 1e-9

# Macro 3-segment energy arc constants calibrated on 26,243 complete v3 corpus pieces
# (<= 16384 tokens, >= 60s): E = 0.5 * z(Vel) + 0.5 * z(log1p(Dens)).
ENERGY_ARC_NAMES: tuple[str, ...] = ("STEADY", "ARCH", "VALLEY", "RISE", "FADE")
ARC_MIN_NOTES = 30
ARC_MIN_SPAN_SEC = 30.0
ARC_VEL_MEAN = 60.71
ARC_VEL_STD = 11.39
ARC_LOG_DENS_MEAN = 2.073
ARC_LOG_DENS_STD = 0.443
ARC_STEADY_THRESHOLD = 0.216
ARC_MARGIN_THRESHOLD = 0.075

# Corpus-calibrated musical profile bucket thresholds (31,688-piece v3 corpus tertiles).
PACE_TERTILE_CUTS: tuple[float, float] = (3.39, 5.15)
TEXTURE_TERTILE_CUTS: tuple[float, float] = (1.60, 1.94)
VOICING_TERTILE_CUTS: tuple[float, float] = (7.84, 11.53)
VOICING_MIN_MULTI_ONSET_RATIO = 0.20
DYNAMICS_TERTILE_CUTS: tuple[float, float] = (58.07, 66.77)
HARMONY_TERTILE_CUTS: tuple[float, float] = (3.12, 3.33)

# Precomputed zero-mean unit-norm Krumhansl-Schmuckler key template matrix (24 x 12).
_KS_KEY_LABELS: tuple[str, ...] = tuple(
    [f"{name} maj" for name in MAJOR_KEY_NAMES] + [f"{name} min" for name in MINOR_KEY_NAMES]
)


def _build_ks_matrix() -> np.ndarray:
    rows: list[np.ndarray] = []
    for profile in (KS_MAJOR_PROFILE, KS_MINOR_PROFILE):
        for root in range(12):
            rolled = np.roll(profile, root)
            centered = rolled - float(np.mean(rolled))
            norm = float(np.linalg.norm(centered))
            rows.append(centered / norm)
    return np.stack(rows, axis=0)


_KS_NORM_MATRIX: np.ndarray = _build_ks_matrix()

# Default thresholds for degenerate generation failure flags.
DEFAULT_SILENCE_LOOP_MAX_GAP_SEC = 5.0
DEFAULT_SILENCE_LOOP_RATIO = 0.5
DEFAULT_REPEATED_NGRAM_SIZE = 4
DEFAULT_REPEATED_NGRAM_MIN_NOTES = 12
DEFAULT_REPEATED_NGRAM_RATIO = 0.5
DEFAULT_REPEATED_SAME_PITCH_RUN = 8


@dataclass(frozen=True)
class MetricThresholds:
    """Thresholds controlling degenerate silence-loop and repetition flags.

    - ``silence_loop_flag`` triggers when ``note_count == 0``,
      ``max_internal_silence_sec >= silence_loop_max_gap_sec``, or
      ``silence_ratio >= silence_loop_ratio``.
    - ``repeated_pattern_flag`` triggers when the longest consecutive identical
      pitch run is ``>= repeated_same_pitch_run``, or when
      ``note_count >= repeated_ngram_min_notes`` and the fraction of repeated
      pitch n-grams (``1 - unique_ngrams / total_ngrams``) is
      ``>= repeated_ngram_ratio``.
    """

    silence_loop_max_gap_sec: float = DEFAULT_SILENCE_LOOP_MAX_GAP_SEC
    silence_loop_ratio: float = DEFAULT_SILENCE_LOOP_RATIO
    repeated_ngram_size: int = DEFAULT_REPEATED_NGRAM_SIZE
    repeated_ngram_min_notes: int = DEFAULT_REPEATED_NGRAM_MIN_NOTES
    repeated_ngram_ratio: float = DEFAULT_REPEATED_NGRAM_RATIO
    repeated_same_pitch_run: int = DEFAULT_REPEATED_SAME_PITCH_RUN

    def __post_init__(self) -> None:
        if self.silence_loop_max_gap_sec <= 0.0:
            raise ValueError(
                f"silence_loop_max_gap_sec must be > 0, got {self.silence_loop_max_gap_sec}"
            )
        if not (0.0 < self.silence_loop_ratio <= 1.0):
            raise ValueError(
                f"silence_loop_ratio must be in (0, 1], got {self.silence_loop_ratio}"
            )
        if self.repeated_ngram_size < 2:
            raise ValueError(
                f"repeated_ngram_size must be >= 2, got {self.repeated_ngram_size}"
            )
        if self.repeated_ngram_min_notes < self.repeated_ngram_size:
            raise ValueError(
                "repeated_ngram_min_notes must be >= repeated_ngram_size"
            )
        if not (0.0 < self.repeated_ngram_ratio <= 1.0):
            raise ValueError(
                f"repeated_ngram_ratio must be in (0, 1], got {self.repeated_ngram_ratio}"
            )
        if self.repeated_same_pitch_run < 2:
            raise ValueError(
                f"repeated_same_pitch_run must be >= 2, got {self.repeated_same_pitch_run}"
            )


@dataclass(frozen=True)
class MidiMetrics:
    """Objective symbolic musical quality diagnostics for a single MIDI sequence.

    Notes on time-based metrics:
    - ``silence_ratio`` is the fraction of ``duration_sec`` with zero active
      sounding notes (including leading, internal, and trailing silence).
    - ``max_consecutive_silence_sec`` is the longest contiguous silent span
      (including leading and trailing silence), whereas
      ``max_internal_silence_sec`` measures only silent gaps bounded by note
      events on both sides so natural trailing fadeouts do not trigger
      ``silence_loop_flag``.
    - ``mean_polyphony`` is the time-weighted average number of simultaneously
      active distinct pitches over non-silent (sounding) duration so chordal
      density is not distorted by pauses.
    - ``onset_count``, ``onset_rate``, ``mean_chord_size``,
      ``multi_onset_ratio``, ``chord_ge3_ratio``, ``top_voice_vel_lead``, and
      ``top_voice_repeat_ratio`` group note-on events occurring within
      ``DEFAULT_ONSET_CLUSTER_SEC`` (40 ms) into rhythmic onset clusters.
    - ``energy_arc`` and ``energy_segments`` classify 3-segment (open/mid/end)
      standardized composite energy ``0.5 * z(Vel) + 0.5 * z(log1p(Dens))``
      into ``STEADY | ARCH | VALLEY | RISE | FADE``.
    """

    name: str
    path: str | None
    note_count: int
    duration_sec: float
    note_density: float
    silence_ratio: float
    max_consecutive_silence_sec: float
    min_pitch: int | None
    max_pitch: int | None
    pitch_range: int
    pitch_class_entropy: float
    mean_polyphony: float
    max_polyphony: int
    pedal_event_count: int
    pedal_event_rate: float
    repeated_pattern_flag: bool
    silence_loop_flag: bool
    estimated_key: str | None = None
    key_correlation: float = 0.0
    onset_count: int = 0
    onset_rate: float = 0.0
    mean_chord_size: float = 0.0
    multi_onset_ratio: float = 0.0
    chord_ge3_ratio: float = 0.0
    top_voice_vel_lead: float | None = None
    top_voice_repeat_ratio: float = 0.0
    mean_velocity: float = 0.0
    velocity_std: float = 0.0
    mean_pitch: float = 0.0
    max_internal_silence_sec: float = 0.0
    energy_arc: str | None = None
    energy_segments: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OnsetVoicingStats:
    """Cluster-level rhythmic, chordal, and top-voice voicing statistics."""

    onset_count: int
    mean_chord_size: float
    multi_onset_ratio: float
    chord_ge3_ratio: float
    top_voice_vel_lead: float | None
    top_voice_repeat_ratio: float


@dataclass(frozen=True)
class TonalSegment:
    """Segmented musical & Krumhansl-Schmuckler tonal summary for a time window."""

    start_sec: float
    end_sec: float
    note_count: int
    note_density: float
    mean_velocity: float
    velocity_std: float
    min_pitch: int | None
    max_pitch: int | None
    mean_pitch: float
    estimated_key: str | None
    key_correlation: float
    pedal_event_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _NoteEvent:
    onset_sec: float
    duration_sec: float
    pitch: int
    velocity: int


@dataclass(frozen=True)
class BatchMidiSummary:
    """Aggregated summary statistics across a batch of evaluated MIDI files."""

    file_count: int
    total_notes: int
    total_duration_sec: float
    mean_note_count: float
    mean_duration_sec: float
    mean_note_density: float
    mean_silence_ratio: float
    max_consecutive_silence_sec: float
    mean_pitch_range: float
    mean_pitch_class_entropy: float
    mean_polyphony: float
    max_polyphony: int
    mean_pedal_event_rate: float
    repeated_pattern_count: int
    silence_loop_count: int
    repeated_pattern_rate: float
    silence_loop_rate: float
    mean_onset_rate: float = 0.0
    mean_chord_size: float = 0.0
    mean_multi_onset_ratio: float = 0.0
    mean_chord_ge3_ratio: float = 0.0
    mean_top_voice_vel_lead: float | None = None
    mean_top_voice_repeat_ratio: float = 0.0
    mean_velocity: float = 0.0
    mean_velocity_std: float = 0.0
    mean_pitch: float = 0.0
    max_internal_silence_sec: float = 0.0
    arc_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_key_ks(
    pitch_class_weights: Sequence[float] | np.ndarray,
) -> tuple[str | None, float]:
    """Estimate musical key via Krumhansl-Schmuckler Pearson correlation over 24 keys.

    Returns ``(key_name, pearson_r)`` such as ``("C# min", 0.82)``, or
    ``(None, 0.0)`` when the pitch-class profile is empty or constant.
    """
    hist = np.asarray(pitch_class_weights, dtype=np.float64)
    if hist.shape != (12,):
        raise ValueError(f"pitch_class_weights must have shape (12,), got {hist.shape}")
    centered = hist - float(np.mean(hist))
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-12:
        return None, 0.0
    correlations = _KS_NORM_MATRIX @ (centered / norm)
    best_idx = int(np.argmax(correlations))
    return _KS_KEY_LABELS[best_idx], float(correlations[best_idx])


def _estimate_key_from_notes(
    notes: Sequence[_NoteEvent],
    *,
    min_notes: int = DEFAULT_KS_MIN_NOTES,
    max_note_weight_sec: float = DEFAULT_KS_MAX_NOTE_WEIGHT_SEC,
) -> tuple[str | None, float]:
    """Estimate key from note events weighted by capped duration and velocity."""
    if len(notes) < min_notes:
        return None, 0.0
    hist = np.zeros(12, dtype=np.float64)
    for note in notes:
        weight = min(max(note.duration_sec, 0.01), max_note_weight_sec) * (note.velocity / 100.0)
        hist[note.pitch % 12] += weight
    return estimate_key_ks(hist)


def _compute_pitch_class_entropy(pitches: Sequence[int] | np.ndarray) -> float:
    """Compute Shannon entropy (in bits, 0..log2(12)) over the 12 pitch classes."""
    if len(pitches) == 0:
        return 0.0
    pitch_classes = np.asarray(pitches, dtype=np.int64) % 12
    counts = np.bincount(pitch_classes, minlength=12)
    nonzero = counts[counts > 0].astype(np.float64)
    probs = nonzero / float(len(pitches))
    entropy = float(-np.sum(probs * np.log2(probs)))
    return max(0.0, entropy)


def _max_consecutive_pitch_run(pitches: Sequence[int]) -> int:
    """Return the longest contiguous run of identical MIDI note-on pitches."""
    if not pitches:
        return 0
    longest = 1
    current = 1
    prev_pitch = pitches[0]
    for pitch in pitches[1:]:
        if pitch == prev_pitch:
            current += 1
            longest = max(longest, current)
        else:
            prev_pitch = pitch
            current = 1
    return longest


def _repeated_ngram_ratio(pitches: Sequence[int], ngram_size: int) -> float:
    """Compute fraction of pitch n-grams that are duplicates of an earlier n-gram."""
    total_ngrams = len(pitches) - ngram_size + 1
    if total_ngrams <= 0:
        return 0.0
    unique_ngrams = len({tuple(pitches[idx : idx + ngram_size]) for idx in range(total_ngrams)})
    return 1.0 - (unique_ngrams / float(total_ngrams))


def compute_onset_and_voicing_stats(
    onset_times: Sequence[float],
    pitches: Sequence[int],
    velocities: Sequence[int | float],
    *,
    cluster_sec: float = DEFAULT_ONSET_CLUSTER_SEC,
) -> OnsetVoicingStats:
    """Group note-ons within ``cluster_sec`` and compute chordal & top-voice voicing metrics.

    Expects time-ordered parallel arrays ``(onset_times, pitches, velocities)``.
    Shared pure core usable by both MIDI analysis and future token-stream labeling.
    """
    n = len(onset_times)
    if n == 0:
        return OnsetVoicingStats(
            onset_count=0,
            mean_chord_size=0.0,
            multi_onset_ratio=0.0,
            chord_ge3_ratio=0.0,
            top_voice_vel_lead=None,
            top_voice_repeat_ratio=0.0,
        )
    if len(pitches) != n or len(velocities) != n:
        raise ValueError("onset_times, pitches, and velocities must have identical length")

    cutoff = cluster_sec + ONSET_CLUSTER_EPS_SEC
    onset_count = 0
    chord_ge2_count = 0
    chord_ge3_count = 0
    lead_sum = 0.0
    top_pitches: list[int] = []

    cluster_start = onset_times[0]
    cl_start_idx = 0

    def _finalize_cluster(start_idx: int, end_idx: int) -> None:
        nonlocal onset_count, chord_ge2_count, chord_ge3_count, lead_sum
        onset_count += 1
        max_p = pitches[start_idx]
        if end_idx - start_idx == 1:
            top_pitches.append(max_p)
            return
        distinct_pitches: set[int] = {max_p}
        for j in range(start_idx + 1, end_idx):
            p = pitches[j]
            if p > max_p:
                max_p = p
            distinct_pitches.add(p)
        top_pitches.append(max_p)
        num_distinct = len(distinct_pitches)
        if num_distinct >= 2:
            chord_ge2_count += 1
            if num_distinct >= 3:
                chord_ge3_count += 1
            top_sum = 0.0
            top_cnt = 0
            low_sum = 0.0
            low_cnt = 0
            for j in range(start_idx, end_idx):
                if pitches[j] == max_p:
                    top_sum += float(velocities[j])
                    top_cnt += 1
                else:
                    low_sum += float(velocities[j])
                    low_cnt += 1
            lead_sum += (top_sum / top_cnt) - (low_sum / low_cnt)

    for i in range(1, n):
        if onset_times[i] - cluster_start > cutoff:
            _finalize_cluster(cl_start_idx, i)
            cluster_start = onset_times[i]
            cl_start_idx = i
    _finalize_cluster(cl_start_idx, n)

    if len(top_pitches) >= 2:
        repeats = sum(
            1 for i in range(1, len(top_pitches)) if top_pitches[i] == top_pitches[i - 1]
        )
        top_voice_repeat_ratio = repeats / float(len(top_pitches) - 1)
    else:
        top_voice_repeat_ratio = 0.0

    return OnsetVoicingStats(
        onset_count=onset_count,
        mean_chord_size=n / float(onset_count),
        multi_onset_ratio=chord_ge2_count / float(onset_count),
        chord_ge3_ratio=chord_ge3_count / float(onset_count),
        top_voice_vel_lead=(lead_sum / float(chord_ge2_count)) if chord_ge2_count > 0 else None,
        top_voice_repeat_ratio=top_voice_repeat_ratio,
    )


def compute_energy_arc(
    onset_times: Sequence[float],
    velocities: Sequence[int | float],
) -> tuple[str | None, tuple[float, float, float] | None]:
    """Classify a sequence's 3-segment macro energy contour into a canonical arc archetype.

    Splits the sounding span ``[first_onset, last_onset]`` into 3 equal thirds and
    evaluates ``E = 0.5 * z(Vel) + 0.5 * z(log1p(Dens))`` using corpus-calibrated
    constants so absolute amplitude is preserved across pieces.
    """
    n = len(onset_times)
    if n < ARC_MIN_NOTES:
        return None, None
    if len(velocities) != n:
        raise ValueError("onset_times and velocities must have identical length")

    t0 = float(onset_times[0])
    t1 = float(onset_times[-1])
    span = t1 - t0
    if span < ARC_MIN_SPAN_SEC:
        return None, None

    seg_sec = span / 3.0
    b1 = t0 + seg_sec
    b2 = t0 + 2.0 * seg_sec

    seg_vel_sums = [0.0, 0.0, 0.0]
    seg_counts = [0, 0, 0]
    total_vel = 0.0
    for t_sec, vel in zip(onset_times, velocities, strict=True):
        v = float(vel)
        total_vel += v
        if t_sec < b1:
            seg_idx = 0
        elif t_sec < b2:
            seg_idx = 1
        else:
            seg_idx = 2
        seg_vel_sums[seg_idx] += v
        seg_counts[seg_idx] += 1

    fallback_vel = total_vel / float(n)
    energies: list[float] = []
    for idx in range(3):
        cnt = seg_counts[idx]
        mean_v = seg_vel_sums[idx] / float(cnt) if cnt > 0 else fallback_vel
        dens = cnt / seg_sec
        z_vel = (mean_v - ARC_VEL_MEAN) / ARC_VEL_STD
        z_dens = (math.log1p(dens) - ARC_LOG_DENS_MEAN) / ARC_LOG_DENS_STD
        energies.append(0.5 * z_vel + 0.5 * z_dens)

    e0, e1, e2 = energies
    e_range = max(energies) - min(energies)
    if e_range < ARC_STEADY_THRESHOLD:
        arc = "STEADY"
    elif (e1 - e0) >= ARC_MARGIN_THRESHOLD and (e1 - e2) >= ARC_MARGIN_THRESHOLD:
        arc = "ARCH"
    elif (e0 - e1) >= ARC_MARGIN_THRESHOLD and (e2 - e1) >= ARC_MARGIN_THRESHOLD:
        arc = "VALLEY"
    elif e2 >= e0:
        arc = "RISE"
    else:
        arc = "FADE"

    return arc, (e0, e1, e2)


def _bucket_tertile(
    value: float,
    cuts: tuple[float, float],
    labels: tuple[str, str, str],
) -> str:
    """Classify a scalar metric into low / mid / high buckets using corpus tertile cuts."""
    low_cut, high_cut = cuts
    if value < low_cut:
        return labels[0]
    if value < high_cut:
        return labels[1]
    return labels[2]


def _classify_profile_labels(
    *,
    note_count: int,
    duration_sec: float,
    onset_rate: float,
    mean_chord_size: float,
    multi_onset_ratio: float,
    top_voice_vel_lead: float | None,
    mean_velocity: float,
    pitch_class_entropy: float,
    energy_arc: str | None,
    is_complete_piece: bool,
) -> dict[str, str | None]:
    """Map objective physical metrics onto the 6 canonical musical profile buckets."""
    if note_count == 0:
        return {
            "pace": None,
            "texture": None,
            "voicing": None,
            "dynamics": None,
            "harmony": None,
            "energy": None,
        }

    pace = (
        _bucket_tertile(
            onset_rate,
            PACE_TERTILE_CUTS,
            ("PACE_SLOW", "PACE_MODERATE", "PACE_FAST"),
        )
        if duration_sec > 0.0
        else None
    )
    texture = _bucket_tertile(
        mean_chord_size,
        TEXTURE_TERTILE_CUTS,
        ("TEXTURE_LINEAR", "TEXTURE_BALANCED", "TEXTURE_CHORDAL"),
    )
    voicing = (
        _bucket_tertile(
            top_voice_vel_lead,
            VOICING_TERTILE_CUTS,
            ("VOICING_BLENDED", "VOICING_BALANCED", "VOICING_CANTABILE"),
        )
        if (
            multi_onset_ratio >= VOICING_MIN_MULTI_ONSET_RATIO
            and top_voice_vel_lead is not None
        )
        else None
    )
    dynamics = _bucket_tertile(
        mean_velocity,
        DYNAMICS_TERTILE_CUTS,
        ("DYNAMICS_SOFT", "DYNAMICS_MODERATE", "DYNAMICS_BOLD"),
    )
    harmony = _bucket_tertile(
        pitch_class_entropy,
        HARMONY_TERTILE_CUTS,
        ("HARMONY_DIATONIC", "HARMONY_COLORFUL", "HARMONY_CHROMATIC"),
    )
    energy = (
        f"ENERGY_{energy_arc}"
        if (is_complete_piece and energy_arc is not None)
        else None
    )
    return {
        "pace": pace,
        "texture": texture,
        "voicing": voicing,
        "dynamics": dynamics,
        "harmony": harmony,
        "energy": energy,
    }


def classify_midi_profile_labels(
    metrics: MidiMetrics,
    *,
    is_complete_piece: bool = True,
) -> dict[str, str | None]:
    """Classify a ``MidiMetrics`` summary into the 6 canonical musical profile buckets."""
    return _classify_profile_labels(
        note_count=metrics.note_count,
        duration_sec=metrics.duration_sec,
        onset_rate=metrics.onset_rate,
        mean_chord_size=metrics.mean_chord_size,
        multi_onset_ratio=metrics.multi_onset_ratio,
        top_voice_vel_lead=metrics.top_voice_vel_lead,
        mean_velocity=metrics.mean_velocity,
        pitch_class_entropy=metrics.pitch_class_entropy,
        energy_arc=metrics.energy_arc,
        is_complete_piece=is_complete_piece,
    )


@lru_cache(maxsize=16)
def _get_token_profile_luts(
    vocab_size: int,
    time_shift_offset: int,
    time_shift_bins_ms: tuple[int, ...],
    velocity_bins: tuple[int, ...],
    duration_bins_ms: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build cached read-only lookup arrays for fast vectorized token-stream profiling."""
    ts_lut = np.zeros(vocab_size, dtype=np.int64)
    ts_lut[time_shift_offset : time_shift_offset + len(time_shift_bins_ms)] = time_shift_bins_ms
    ts_lut.setflags(write=False)

    vel_bins_arr = np.asarray(velocity_bins, dtype=np.int64)
    vel_bins_arr.setflags(write=False)

    dur_bins_arr = np.asarray(duration_bins_ms, dtype=np.int64)
    dur_bins_arr.setflags(write=False)
    return ts_lut, vel_bins_arr, dur_bins_arr


def extract_profile_labels_from_tokens(
    token_ids: Sequence[int] | np.ndarray,
    tokenizer: PianoTokenizer,
    is_complete_piece: bool = True,
) -> dict[str, str | None]:
    """Extract canonical musical profile buckets directly from a v3 token sequence.

    Mirrors ``classify_midi_profile_labels(analyze_midi(tokenizer.decode_to_midi(token_ids)))``
    without constructing a ``mido.MidiFile`` so online dataset labeling stays fast (<2 ms per
    4096-token window). Returns a dict keyed by lowercase profile group name
    (``"pace"``, ``"texture"``, ``"voicing"``, ``"dynamics"``, ``"harmony"``, ``"energy"``)
    mapping to canonical token names (e.g. ``"PACE_MODERATE"``) or ``None`` for UNSPEC.
    """
    arr = np.asarray(token_ids, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"token_ids must be 1D, got shape {arr.shape}")

    if arr.size > 0:
        eos_positions = np.flatnonzero(arr == tokenizer.eos_id)
        if eos_positions.size > 0:
            arr = arr[: int(eos_positions[0])]

    if arr.size == 0:
        return _classify_profile_labels(
            note_count=0,
            duration_sec=0.0,
            onset_rate=0.0,
            mean_chord_size=0.0,
            multi_onset_ratio=0.0,
            top_voice_vel_lead=None,
            mean_velocity=0.0,
            pitch_class_entropy=0.0,
            energy_arc=None,
            is_complete_piece=is_complete_piece,
        )

    min_tok = int(arr.min())
    max_tok = int(arr.max())
    if min_tok < 0 or max_tok >= tokenizer.vocab_size:
        raise ValueError(
            f"Token ID out of range [0, {tokenizer.vocab_size}): min={min_tok}, max={max_tok}"
        )

    note_on_offset = tokenizer.note_on_offset
    dur_offset = tokenizer.duration_offset
    note_pos = np.flatnonzero((arr >= note_on_offset) & (arr < dur_offset))
    note_count = int(note_pos.size)
    if note_count == 0:
        return _classify_profile_labels(
            note_count=0,
            duration_sec=0.0,
            onset_rate=0.0,
            mean_chord_size=0.0,
            multi_onset_ratio=0.0,
            top_voice_vel_lead=None,
            mean_velocity=0.0,
            pitch_class_entropy=0.0,
            energy_arc=None,
            is_complete_piece=is_complete_piece,
        )

    ts_lut, vel_bins_arr, dur_bins_arr = _get_token_profile_luts(
        tokenizer.vocab_size,
        tokenizer.time_shift_offset,
        tokenizer.time_shift_bins_ms,
        tokenizer.velocity_bins,
        tokenizer.duration_bins_ms,
    )
    cum_ticks = np.cumsum(ts_lut[arr], dtype=np.int64)
    final_current_tick = int(cum_ticks[-1])
    note_onset_ticks = cum_ticks[note_pos]

    vel_offset = tokenizer.velocity_offset
    default_dur_ms = tokenizer.config.default_duration_ms
    max_dur_ms = max(tokenizer.duration_bins_ms[-1], default_dur_ms)
    cutoff_tick = final_current_tick - max_dur_ms
    tail_start = int(np.searchsorted(note_onset_ticks, cutoff_tick, side="right"))

    final_tick = final_current_tick
    if tail_start < note_count:
        seen_pitches: set[int] = set()
        arr_len = int(arr.size)
        for idx in range(note_count - 1, tail_start - 1, -1):
            pos = int(note_pos[idx])
            pitch_tok = int(arr[pos])
            if pitch_tok in seen_pitches:
                continue
            seen_pitches.add(pitch_tok)
            next_pos = pos + 1
            if next_pos < arr_len:
                next_tok = int(arr[next_pos])
                if dur_offset <= next_tok < vel_offset:
                    dur_ms = int(dur_bins_arr[next_tok - dur_offset])
                else:
                    dur_ms = default_dur_ms
            else:
                dur_ms = default_dur_ms
            end_tick = int(note_onset_ticks[idx]) + dur_ms
            if end_tick > final_tick:
                final_tick = end_tick

    duration_sec = final_tick / 1000.0
    note_pitches = (arr[note_pos] - note_on_offset) + tokenizer.config.min_pitch

    ts_offset = tokenizer.time_shift_offset
    vel_pos = np.flatnonzero((arr >= vel_offset) & (arr < ts_offset))
    default_vel = int(vel_bins_arr[tokenizer.config.num_velocity_bins // 2])
    if vel_pos.size == 0:
        note_velocities = np.full(note_count, default_vel, dtype=np.int64)
    else:
        vel_lookup = np.empty(vel_pos.size + 1, dtype=np.int64)
        vel_lookup[0] = default_vel
        vel_lookup[1:] = vel_bins_arr[arr[vel_pos] - vel_offset]
        note_velocities = vel_lookup[np.searchsorted(vel_pos, note_pos, side="right")]

    onset_times_sec = (note_onset_ticks * 0.001).tolist()
    pitches_list = note_pitches.tolist()
    velocities_list = note_velocities.tolist()

    onset_stats = compute_onset_and_voicing_stats(
        onset_times_sec,
        pitches_list,
        velocities_list,
    )
    onset_rate = onset_stats.onset_count / duration_sec if duration_sec > 0.0 else 0.0
    mean_velocity = float(np.mean(note_velocities))
    pitch_class_entropy = _compute_pitch_class_entropy(note_pitches)
    energy_arc: str | None = None
    if is_complete_piece:
        energy_arc, _ = compute_energy_arc(onset_times_sec, velocities_list)

    return _classify_profile_labels(
        note_count=note_count,
        duration_sec=duration_sec,
        onset_rate=onset_rate,
        mean_chord_size=onset_stats.mean_chord_size,
        multi_onset_ratio=onset_stats.multi_onset_ratio,
        top_voice_vel_lead=onset_stats.top_voice_vel_lead,
        mean_velocity=mean_velocity,
        pitch_class_entropy=pitch_class_entropy,
        energy_arc=energy_arc,
        is_complete_piece=is_complete_piece,
    )


def analyze_midi(
    midi: mido.MidiFile,
    *,
    name: str = "<in-memory>",
    path: str | None = None,
    thresholds: MetricThresholds | None = None,
) -> MidiMetrics:
    """Analyze an in-memory ``mido.MidiFile`` and return symbolic quality metrics."""
    cfg = thresholds or MetricThresholds()

    note_pitches: list[int] = []
    note_velocities: list[int] = []
    note_onset_times: list[float] = []
    note_events: list[_NoteEvent] = []
    active_note_starts: dict[int, list[tuple[float, int]]] = {}
    active_note_counts: dict[int, int] = {}

    total_duration_sec = 0.0
    silent_duration_sec = 0.0
    sounding_duration_sec = 0.0
    current_silence_sec = 0.0
    max_consecutive_silence_sec = 0.0
    max_internal_silence_sec = 0.0
    seen_first_note = False
    polyphony_time_integral = 0.0
    max_polyphony = 0
    pedal_event_count = 0

    for msg in midi:
        delta_sec = max(0.0, float(msg.time))
        active_polyphony = len(active_note_counts)

        if delta_sec > 0.0:
            total_duration_sec += delta_sec
            if active_polyphony == 0:
                silent_duration_sec += delta_sec
                current_silence_sec += delta_sec
                max_consecutive_silence_sec = max(
                    max_consecutive_silence_sec, current_silence_sec
                )
            else:
                sounding_duration_sec += delta_sec
                polyphony_time_integral += active_polyphony * delta_sec
                current_silence_sec = 0.0

        if msg.is_meta:
            continue

        if msg.type == "note_on" and msg.velocity > 0:
            pitch = int(msg.note)
            velocity = int(msg.velocity)
            if seen_first_note:
                max_internal_silence_sec = max(max_internal_silence_sec, current_silence_sec)
            seen_first_note = True
            note_pitches.append(pitch)
            note_velocities.append(velocity)
            note_onset_times.append(total_duration_sec)
            active_note_starts.setdefault(pitch, []).append((total_duration_sec, velocity))
            active_note_counts[pitch] = active_note_counts.get(pitch, 0) + 1
            max_polyphony = max(max_polyphony, len(active_note_counts))
            current_silence_sec = 0.0
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            pitch = int(msg.note)
            starts = active_note_starts.get(pitch)
            if starts:
                onset_sec, velocity = starts.pop(0)
                note_events.append(
                    _NoteEvent(
                        onset_sec=onset_sec,
                        duration_sec=max(0.001, total_duration_sec - onset_sec),
                        pitch=pitch,
                        velocity=velocity,
                    )
                )
            count = active_note_counts.get(pitch, 0)
            if count <= 1:
                active_note_counts.pop(pitch, None)
            else:
                active_note_counts[pitch] = count - 1
        elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
            pedal_event_count += 1

    # Close any hanging notes at EOF so they still contribute to key estimation.
    for pitch, starts in active_note_starts.items():
        for onset_sec, velocity in starts:
            note_events.append(
                _NoteEvent(
                    onset_sec=onset_sec,
                    duration_sec=max(0.001, total_duration_sec - onset_sec),
                    pitch=pitch,
                    velocity=velocity,
                )
            )

    note_count = len(note_pitches)
    note_density = note_count / total_duration_sec if total_duration_sec > 0.0 else 0.0
    onset_stats = compute_onset_and_voicing_stats(
        note_onset_times, note_pitches, note_velocities
    )
    onset_rate = onset_stats.onset_count / total_duration_sec if total_duration_sec > 0.0 else 0.0
    energy_arc, energy_segments = compute_energy_arc(note_onset_times, note_velocities)
    if total_duration_sec > 0.0:
        silence_ratio = min(1.0, max(0.0, silent_duration_sec / total_duration_sec))
    else:
        silence_ratio = 1.0 if note_count == 0 else 0.0

    if note_count > 0:
        min_pitch: int | None = min(note_pitches)
        max_pitch: int | None = max(note_pitches)
        pitch_range = max_pitch - min_pitch
        mean_pitch = sum(note_pitches) / float(note_count)
        vel_arr = np.asarray(note_velocities, dtype=np.float64)
        mean_velocity = float(np.mean(vel_arr))
        velocity_std = float(np.std(vel_arr))
    else:
        min_pitch = None
        max_pitch = None
        pitch_range = 0
        mean_pitch = 0.0
        mean_velocity = 0.0
        velocity_std = 0.0

    pitch_class_entropy = _compute_pitch_class_entropy(note_pitches)
    estimated_key, key_correlation = _estimate_key_from_notes(note_events)
    mean_polyphony = (
        polyphony_time_integral / sounding_duration_sec if sounding_duration_sec > 0.0 else 0.0
    )
    pedal_event_rate = pedal_event_count / total_duration_sec if total_duration_sec > 0.0 else 0.0

    silence_loop_flag = (
        note_count == 0
        or max_internal_silence_sec >= cfg.silence_loop_max_gap_sec
        or silence_ratio >= cfg.silence_loop_ratio
    )

    same_pitch_run = _max_consecutive_pitch_run(note_pitches)
    ngram_repeat_ratio = (
        _repeated_ngram_ratio(note_pitches, cfg.repeated_ngram_size)
        if note_count >= cfg.repeated_ngram_min_notes
        else 0.0
    )
    repeated_pattern_flag = (
        same_pitch_run >= cfg.repeated_same_pitch_run
        or ngram_repeat_ratio >= cfg.repeated_ngram_ratio
    )

    return MidiMetrics(
        name=name,
        path=path,
        note_count=note_count,
        duration_sec=total_duration_sec,
        note_density=note_density,
        silence_ratio=silence_ratio,
        max_consecutive_silence_sec=max_consecutive_silence_sec,
        min_pitch=min_pitch,
        max_pitch=max_pitch,
        pitch_range=pitch_range,
        pitch_class_entropy=pitch_class_entropy,
        mean_polyphony=mean_polyphony,
        max_polyphony=max_polyphony,
        pedal_event_count=pedal_event_count,
        pedal_event_rate=pedal_event_rate,
        repeated_pattern_flag=repeated_pattern_flag,
        silence_loop_flag=silence_loop_flag,
        estimated_key=estimated_key,
        key_correlation=key_correlation,
        onset_count=onset_stats.onset_count,
        onset_rate=onset_rate,
        mean_chord_size=onset_stats.mean_chord_size,
        multi_onset_ratio=onset_stats.multi_onset_ratio,
        chord_ge3_ratio=onset_stats.chord_ge3_ratio,
        top_voice_vel_lead=onset_stats.top_voice_vel_lead,
        top_voice_repeat_ratio=onset_stats.top_voice_repeat_ratio,
        mean_velocity=mean_velocity,
        velocity_std=velocity_std,
        mean_pitch=mean_pitch,
        max_internal_silence_sec=max_internal_silence_sec,
        energy_arc=energy_arc,
        energy_segments=energy_segments,
    )


def analyze_midi_timeline(
    midi: mido.MidiFile,
    *,
    segment_sec: float = DEFAULT_TIMELINE_SEGMENT_SEC,
) -> list[TonalSegment]:
    """Compute a segmented tonal & dynamic timeline over fixed time windows."""
    if not math.isfinite(segment_sec) or segment_sec <= 0.0:
        raise ValueError(f"segment_sec must be finite and > 0, got {segment_sec}")

    note_events: list[_NoteEvent] = []
    pedal_times: list[float] = []
    active_note_starts: dict[int, list[tuple[float, int]]] = {}
    total_duration_sec = 0.0

    for msg in midi:
        delta_sec = max(0.0, float(msg.time))
        if delta_sec > 0.0:
            total_duration_sec += delta_sec
        if msg.is_meta:
            continue
        if msg.type == "note_on" and msg.velocity > 0:
            active_note_starts.setdefault(int(msg.note), []).append(
                (total_duration_sec, int(msg.velocity))
            )
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            starts = active_note_starts.get(int(msg.note))
            if starts:
                onset_sec, velocity = starts.pop(0)
                note_events.append(
                    _NoteEvent(
                        onset_sec=onset_sec,
                        duration_sec=max(0.001, total_duration_sec - onset_sec),
                        pitch=int(msg.note),
                        velocity=velocity,
                    )
                )
        elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
            pedal_times.append(total_duration_sec)

    for pitch, starts in active_note_starts.items():
        for onset_sec, velocity in starts:
            note_events.append(
                _NoteEvent(
                    onset_sec=onset_sec,
                    duration_sec=max(0.001, total_duration_sec - onset_sec),
                    pitch=pitch,
                    velocity=velocity,
                )
            )

    if total_duration_sec <= 0.0:
        return []

    num_segments = max(1, int(math.ceil(total_duration_sec / segment_sec)))
    buckets_notes: list[list[_NoteEvent]] = [[] for _ in range(num_segments)]
    buckets_pedals: list[int] = [0] * num_segments

    for note in note_events:
        idx = min(num_segments - 1, int(note.onset_sec // segment_sec))
        buckets_notes[idx].append(note)
    for p_time in pedal_times:
        idx = min(num_segments - 1, int(p_time // segment_sec))
        buckets_pedals[idx] += 1

    segments: list[TonalSegment] = []
    for idx in range(num_segments):
        start_sec = idx * segment_sec
        end_sec = min(total_duration_sec, (idx + 1) * segment_sec)
        span_sec = max(1e-6, end_sec - start_sec)
        seg_notes = buckets_notes[idx]
        if seg_notes:
            vels = np.array([n.velocity for n in seg_notes], dtype=np.float64)
            pitches = np.array([n.pitch for n in seg_notes], dtype=np.int64)
            est_key, key_r = _estimate_key_from_notes(seg_notes)
            segments.append(
                TonalSegment(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    note_count=len(seg_notes),
                    note_density=len(seg_notes) / span_sec,
                    mean_velocity=float(np.mean(vels)),
                    velocity_std=float(np.std(vels)),
                    min_pitch=int(np.min(pitches)),
                    max_pitch=int(np.max(pitches)),
                    mean_pitch=float(np.mean(pitches)),
                    estimated_key=est_key,
                    key_correlation=key_r,
                    pedal_event_count=buckets_pedals[idx],
                )
            )
        else:
            segments.append(
                TonalSegment(
                    start_sec=start_sec,
                    end_sec=end_sec,
                    note_count=0,
                    note_density=0.0,
                    mean_velocity=0.0,
                    velocity_std=0.0,
                    min_pitch=None,
                    max_pitch=None,
                    mean_pitch=0.0,
                    estimated_key=None,
                    key_correlation=0.0,
                    pedal_event_count=buckets_pedals[idx],
                )
            )
    return segments


def analyze_midi_file_timeline(
    midi_path: str | Path,
    *,
    segment_sec: float = DEFAULT_TIMELINE_SEGMENT_SEC,
) -> list[TonalSegment]:
    """Load a MIDI file from disk and compute its segmented tonal & dynamic timeline."""
    src = Path(midi_path)
    if not src.is_file():
        raise FileNotFoundError(f"MIDI file not found: {src}")
    midi = mido.MidiFile(str(src))
    return analyze_midi_timeline(midi, segment_sec=segment_sec)


def analyze_midi_file(
    midi_path: str | Path,
    *,
    thresholds: MetricThresholds | None = None,
) -> MidiMetrics:
    """Load a MIDI file from disk and compute its symbolic quality metrics."""
    src = Path(midi_path)
    if not src.is_file():
        raise FileNotFoundError(f"MIDI file not found: {src}")
    midi = mido.MidiFile(str(src))
    return analyze_midi(midi, name=src.name, path=str(src), thresholds=thresholds)


def summarize_midi_metrics(metrics: Sequence[MidiMetrics]) -> BatchMidiSummary:
    """Aggregate per-file ``MidiMetrics`` into a ``BatchMidiSummary``."""
    count = len(metrics)
    if count == 0:
        return BatchMidiSummary(
            file_count=0,
            total_notes=0,
            total_duration_sec=0.0,
            mean_note_count=0.0,
            mean_duration_sec=0.0,
            mean_note_density=0.0,
            mean_silence_ratio=0.0,
            max_consecutive_silence_sec=0.0,
            mean_pitch_range=0.0,
            mean_pitch_class_entropy=0.0,
            mean_polyphony=0.0,
            max_polyphony=0,
            mean_pedal_event_rate=0.0,
            repeated_pattern_count=0,
            silence_loop_count=0,
            repeated_pattern_rate=0.0,
            silence_loop_rate=0.0,
            mean_onset_rate=0.0,
            mean_chord_size=0.0,
        )

    total_notes = sum(item.note_count for item in metrics)
    total_duration_sec = sum(item.duration_sec for item in metrics)
    repeated_count = sum(1 for item in metrics if item.repeated_pattern_flag)
    silence_count = sum(1 for item in metrics if item.silence_loop_flag)
    valid_leads = [
        item.top_voice_vel_lead for item in metrics if item.top_voice_vel_lead is not None
    ]
    arc_counts: dict[str, int] = {}
    for item in metrics:
        if item.energy_arc is not None:
            arc_counts[item.energy_arc] = arc_counts.get(item.energy_arc, 0) + 1

    return BatchMidiSummary(
        file_count=count,
        total_notes=total_notes,
        total_duration_sec=total_duration_sec,
        mean_note_count=total_notes / count,
        mean_duration_sec=total_duration_sec / count,
        mean_note_density=sum(item.note_density for item in metrics) / count,
        mean_silence_ratio=sum(item.silence_ratio for item in metrics) / count,
        max_consecutive_silence_sec=max(item.max_consecutive_silence_sec for item in metrics),
        mean_pitch_range=sum(item.pitch_range for item in metrics) / count,
        mean_pitch_class_entropy=sum(item.pitch_class_entropy for item in metrics) / count,
        mean_polyphony=sum(item.mean_polyphony for item in metrics) / count,
        max_polyphony=max(item.max_polyphony for item in metrics),
        mean_pedal_event_rate=sum(item.pedal_event_rate for item in metrics) / count,
        repeated_pattern_count=repeated_count,
        silence_loop_count=silence_count,
        repeated_pattern_rate=repeated_count / count,
        silence_loop_rate=silence_count / count,
        mean_onset_rate=sum(item.onset_rate for item in metrics) / count,
        mean_chord_size=sum(item.mean_chord_size for item in metrics) / count,
        mean_multi_onset_ratio=sum(item.multi_onset_ratio for item in metrics) / count,
        mean_chord_ge3_ratio=sum(item.chord_ge3_ratio for item in metrics) / count,
        mean_top_voice_vel_lead=(
            sum(valid_leads) / len(valid_leads) if valid_leads else None
        ),
        mean_top_voice_repeat_ratio=sum(item.top_voice_repeat_ratio for item in metrics) / count,
        mean_velocity=sum(item.mean_velocity for item in metrics) / count,
        mean_velocity_std=sum(item.velocity_std for item in metrics) / count,
        mean_pitch=sum(item.mean_pitch for item in metrics) / count,
        max_internal_silence_sec=max(item.max_internal_silence_sec for item in metrics),
        arc_counts=arc_counts,
    )


def discover_midi_paths(
    inputs: Sequence[str | Path],
    *,
    recursive: bool = True,
) -> list[Path]:
    """Expand a sequence of MIDI files and/or directories into sorted unique MIDI paths."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    for raw_input in inputs:
        path = Path(raw_input)
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")

        if path.is_file():
            if path.suffix.lower() not in MIDI_EXTENSIONS:
                raise ValueError(f"Expected a .mid or .midi file, got: {path}")
            candidates = [path]
        elif path.is_dir():
            iterator = path.rglob("*") if recursive else path.iterdir()
            candidates = sorted(
                item
                for item in iterator
                if item.is_file() and item.suffix.lower() in MIDI_EXTENSIONS
            )
        else:
            raise ValueError(f"Unsupported input path: {path}")

        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(candidate)

    if not discovered:
        joined = ", ".join(str(item) for item in inputs)
        raise FileNotFoundError(f"No .mid or .midi files found in: {joined}")
    return discovered


def evaluate_midi_paths(
    inputs: Sequence[str | Path],
    *,
    recursive: bool = True,
    thresholds: MetricThresholds | None = None,
) -> tuple[list[MidiMetrics], BatchMidiSummary]:
    """Evaluate one or more MIDI files/directories and return per-file metrics and batch summary."""
    midi_paths = discover_midi_paths(inputs, recursive=recursive)
    per_file = [analyze_midi_file(path, thresholds=thresholds) for path in midi_paths]
    summary = summarize_midi_metrics(per_file)
    return per_file, summary


def _format_flags(item: MidiMetrics) -> str:
    flags: list[str] = []
    if item.repeated_pattern_flag:
        flags.append("REPEAT")
    if item.silence_loop_flag:
        flags.append("SILENCE")
    return ",".join(flags) if flags else "OK"


def _format_pitch_span(item: MidiMetrics) -> str:
    if item.min_pitch is None or item.max_pitch is None:
        return "-"
    return f"{item.min_pitch}-{item.max_pitch}({item.pitch_range})"


def _format_key(estimated_key: str | None, correlation: float) -> str:
    if estimated_key is None:
        return "-"
    return f"{estimated_key}({correlation:.2f})"


def _format_velocity(mean_vel: float, vel_std: float, note_count: int) -> str:
    if note_count == 0:
        return "-"
    return f"{mean_vel:.0f}±{vel_std:.0f}"


def _format_tv_lead(lead: float | None) -> str:
    if lead is None:
        return "-"
    return f"{lead:+.1f}"


def _format_arc_summary(arc_counts: dict[str, int]) -> str:
    if not arc_counts:
        return "-"
    top_arc, top_count = max(arc_counts.items(), key=lambda pair: (pair[1], pair[0]))
    return f"{top_arc}({top_count})"


def format_metrics_table(
    metrics: Sequence[MidiMetrics],
    summary: BatchMidiSummary | None = None,
) -> str:
    """Format per-file MIDI metrics and optional batch summary as a readable ASCII table."""
    headers = (
        "File",
        "Notes",
        "Dur(s)",
        "Dens",
        "Ons/s",
        "ChSz",
        "Vel(m±s)",
        "TVLead",
        "Arc",
        "Sil%",
        "MaxGap",
        "Pitch(Rng)",
        "PCEnt",
        "Key(r)",
        "Poly(m/M)",
        "Ped/s",
        "Flags",
    )
    rows: list[tuple[str, ...]] = [
        (
            item.name,
            str(item.note_count),
            f"{item.duration_sec:.2f}",
            f"{item.note_density:.2f}",
            f"{item.onset_rate:.2f}",
            f"{item.mean_chord_size:.2f}",
            _format_velocity(item.mean_velocity, item.velocity_std, item.note_count),
            _format_tv_lead(item.top_voice_vel_lead),
            item.energy_arc or "-",
            f"{item.silence_ratio * 100.0:.1f}%",
            f"{item.max_internal_silence_sec:.2f}s",
            _format_pitch_span(item),
            f"{item.pitch_class_entropy:.2f}",
            _format_key(item.estimated_key, item.key_correlation),
            f"{item.mean_polyphony:.2f}/{item.max_polyphony}",
            f"{item.pedal_event_rate:.2f}",
            _format_flags(item),
        )
        for item in metrics
    ]

    summary_row: tuple[str, ...] | None = None
    if summary is not None and summary.file_count > 0:
        flag_summary = (
            f"rep={summary.repeated_pattern_count}/{summary.file_count} "
            f"sil={summary.silence_loop_count}/{summary.file_count}"
        )
        valid_r = [item.key_correlation for item in metrics if item.estimated_key is not None]
        mean_r_str = f"avg(r={sum(valid_r) / len(valid_r):.2f})" if valid_r else "-"
        summary_row = (
            f"SUMMARY ({summary.file_count} files)",
            f"{summary.mean_note_count:.1f}",
            f"{summary.mean_duration_sec:.2f}",
            f"{summary.mean_note_density:.2f}",
            f"{summary.mean_onset_rate:.2f}",
            f"{summary.mean_chord_size:.2f}",
            _format_velocity(summary.mean_velocity, summary.mean_velocity_std, summary.total_notes),
            _format_tv_lead(summary.mean_top_voice_vel_lead),
            _format_arc_summary(summary.arc_counts),
            f"{summary.mean_silence_ratio * 100.0:.1f}%",
            f"{summary.max_internal_silence_sec:.2f}s",
            f"avg({summary.mean_pitch_range:.1f})",
            f"{summary.mean_pitch_class_entropy:.2f}",
            mean_r_str,
            f"{summary.mean_polyphony:.2f}/{summary.max_polyphony}",
            f"{summary.mean_pedal_event_rate:.2f}",
            flag_summary,
        )

    all_rows = [headers, *rows]
    if summary_row is not None:
        all_rows.append(summary_row)

    widths = [max(len(row[col]) for row in all_rows) for col in range(len(headers))]

    def render_row(row: tuple[str, ...]) -> str:
        cells = [row[0].ljust(widths[0])]
        for col in range(1, len(headers) - 1):
            cells.append(row[col].rjust(widths[col]))
        cells.append(row[-1].ljust(widths[-1]))
        return "  ".join(cells)

    separator = "-" * len(render_row(headers))
    lines = [render_row(headers), separator, *(render_row(row) for row in rows)]
    if summary_row is not None:
        lines.append(separator)
        lines.append(render_row(summary_row))
    return "\n".join(lines)


def _format_mmss(sec: float) -> str:
    total = int(round(sec))
    return f"{total // 60}:{total % 60:02d}"


def format_tonal_timeline(
    name: str,
    segments: Sequence[TonalSegment],
    *,
    global_key: str | None = None,
    global_correlation: float = 0.0,
) -> str:
    """Format a per-file segmented Krumhansl-Schmuckler tonal & dynamic timeline."""
    key_desc = _format_key(global_key, global_correlation)
    title = f"TONAL TIMELINE: {name} | Global Key: {key_desc}"
    if not segments:
        return f"{title}\n  (no timed events)"

    headers = ("Window", "Notes", "Dens", "Vel(m±s)", "Pitch(min-max/avg)", "Key(r)", "PedEv")
    rows: list[tuple[str, ...]] = []
    for seg in segments:
        window = f"{_format_mmss(seg.start_sec)}-{_format_mmss(seg.end_sec)}"
        if seg.note_count == 0:
            rows.append((window, "0", "0.00", "-", "-", "-", str(seg.pedal_event_count)))
        else:
            vel_str = f"{seg.mean_velocity:.1f}±{seg.velocity_std:.1f}"
            pitch_str = f"{seg.min_pitch}-{seg.max_pitch}({seg.mean_pitch:.1f})"
            rows.append(
                (
                    window,
                    str(seg.note_count),
                    f"{seg.note_density:.2f}",
                    vel_str,
                    pitch_str,
                    _format_key(seg.estimated_key, seg.key_correlation),
                    str(seg.pedal_event_count),
                )
            )

    all_rows = [headers, *rows]
    widths = [max(len(row[col]) for row in all_rows) for col in range(len(headers))]

    def render_row(row: tuple[str, ...]) -> str:
        cells = [row[0].ljust(widths[0])]
        for col in range(1, len(headers)):
            cells.append(row[col].rjust(widths[col]))
        return "  ".join(cells)

    separator = "-" * len(render_row(headers))
    return "\n".join([title, render_row(headers), separator, *(render_row(r) for r in rows)])

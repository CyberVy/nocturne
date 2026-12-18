"""Objective symbolic MIDI quality diagnostics for solo-piano evaluation.

Single concern owner for inspecting MIDI files and batches to compute musical
and structural metrics (note density, silence ratios/gaps, pitch range,
pitch-class entropy, polyphony, sustain pedal rate, and degenerate loop flags).
Decoupled from model generation and audio rendering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mido
import numpy as np

SUSTAIN_CC = 64
MIDI_EXTENSIONS: frozenset[str] = frozenset({".mid", ".midi"})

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
      ``max_consecutive_silence_sec >= silence_loop_max_gap_sec``, or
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
      (including leading and trailing silence).
    - ``mean_polyphony`` is the time-weighted average number of simultaneously
      active distinct pitches over non-silent (sounding) duration so chordal
      density is not distorted by pauses.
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_pitch_class_entropy(pitches: Sequence[int]) -> float:
    """Compute Shannon entropy (in bits, 0..log2(12)) over the 12 pitch classes."""
    if not pitches:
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
    active_note_counts: dict[int, int] = {}

    total_duration_sec = 0.0
    silent_duration_sec = 0.0
    sounding_duration_sec = 0.0
    current_silence_sec = 0.0
    max_consecutive_silence_sec = 0.0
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
            note_pitches.append(pitch)
            active_note_counts[pitch] = active_note_counts.get(pitch, 0) + 1
            max_polyphony = max(max_polyphony, len(active_note_counts))
            current_silence_sec = 0.0
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            pitch = int(msg.note)
            count = active_note_counts.get(pitch, 0)
            if count <= 1:
                active_note_counts.pop(pitch, None)
            else:
                active_note_counts[pitch] = count - 1
        elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
            pedal_event_count += 1

    note_count = len(note_pitches)
    note_density = note_count / total_duration_sec if total_duration_sec > 0.0 else 0.0
    if total_duration_sec > 0.0:
        silence_ratio = min(1.0, max(0.0, silent_duration_sec / total_duration_sec))
    else:
        silence_ratio = 1.0 if note_count == 0 else 0.0

    if note_count > 0:
        min_pitch: int | None = min(note_pitches)
        max_pitch: int | None = max(note_pitches)
        pitch_range = max_pitch - min_pitch
    else:
        min_pitch = None
        max_pitch = None
        pitch_range = 0

    pitch_class_entropy = _compute_pitch_class_entropy(note_pitches)
    mean_polyphony = (
        polyphony_time_integral / sounding_duration_sec if sounding_duration_sec > 0.0 else 0.0
    )
    pedal_event_rate = pedal_event_count / total_duration_sec if total_duration_sec > 0.0 else 0.0

    silence_loop_flag = (
        note_count == 0
        or max_consecutive_silence_sec >= cfg.silence_loop_max_gap_sec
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
    )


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
        )

    total_notes = sum(item.note_count for item in metrics)
    total_duration_sec = sum(item.duration_sec for item in metrics)
    repeated_count = sum(1 for item in metrics if item.repeated_pattern_flag)
    silence_count = sum(1 for item in metrics if item.silence_loop_flag)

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
        "Sil%",
        "MaxGap",
        "Pitch(Rng)",
        "PCEnt",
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
            f"{item.silence_ratio * 100.0:.1f}%",
            f"{item.max_consecutive_silence_sec:.2f}s",
            _format_pitch_span(item),
            f"{item.pitch_class_entropy:.2f}",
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
        summary_row = (
            f"SUMMARY ({summary.file_count} files)",
            f"{summary.mean_note_count:.1f}",
            f"{summary.mean_duration_sec:.2f}",
            f"{summary.mean_note_density:.2f}",
            f"{summary.mean_silence_ratio * 100.0:.1f}%",
            f"{summary.max_consecutive_silence_sec:.2f}s",
            f"avg({summary.mean_pitch_range:.1f})",
            f"{summary.mean_pitch_class_entropy:.2f}",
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

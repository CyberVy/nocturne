"""Transparent solo-piano MIDI event tokenizer (Performance-RNN / Music Transformer style).

Token layout (default config, vocab_size = 313):
  - Special tokens (3): PAD=0, BOS=1, EOS=2
  - NOTE_ON (88): MIDI pitches 21..108 (A0..C8)
  - NOTE_OFF (88): MIDI pitches 21..108
  - VELOCITY (32): quantized dynamics bins covering MIDI velocity 1..127
  - TIME_SHIFT (100): 10ms..1000ms in 10ms steps
  - PEDAL (2): PEDAL_OFF, PEDAL_ON for sustain pedal (CC64)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mido

TOKENIZER_VERSION = "v1"
PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108
SUSTAIN_CC = 64

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
NUM_SPECIAL_TOKENS = 3

# 120 BPM (500,000 us/beat) with 500 ticks/beat gives exactly 1 tick per millisecond.
MIDI_TEMPO_US_PER_BEAT = 500_000
MIDI_TICKS_PER_BEAT = 500


@dataclass(frozen=True)
class TokenizerConfig:
    """Serializable configuration for PianoTokenizer."""

    version: str = TOKENIZER_VERSION
    min_pitch: int = PIANO_MIN_PITCH
    max_pitch: int = PIANO_MAX_PITCH
    num_velocity_bins: int = 32
    time_step_ms: int = 10
    max_time_shift_ms: int = 1000
    sustain_threshold: int = 64

    def __post_init__(self) -> None:
        if not (0 <= self.min_pitch <= self.max_pitch <= 127):
            raise ValueError(f"Invalid pitch range: {self.min_pitch}..{self.max_pitch}")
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
    def num_pitches(self) -> int:
        return self.max_pitch - self.min_pitch + 1

    @property
    def num_time_shifts(self) -> int:
        return self.max_time_shift_ms // self.time_step_ms

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TokenizerConfig:
        version = payload.get("version", TOKENIZER_VERSION)
        if version != TOKENIZER_VERSION:
            raise ValueError(
                f"Unsupported tokenizer version '{version}'; expected '{TOKENIZER_VERSION}'"
            )
        return cls(**payload)


class PianoTokenizer:
    """Deterministic, inspectable MIDI event tokenizer for 88-key solo piano."""

    def __init__(self, config: TokenizerConfig | None = None) -> None:
        self.config = config or TokenizerConfig()

        self.pad_id = PAD_TOKEN_ID
        self.bos_id = BOS_TOKEN_ID
        self.eos_id = EOS_TOKEN_ID

        self.note_on_offset = NUM_SPECIAL_TOKENS
        self.note_off_offset = self.note_on_offset + self.config.num_pitches
        self.velocity_offset = self.note_off_offset + self.config.num_pitches
        self.time_shift_offset = self.velocity_offset + self.config.num_velocity_bins
        self.pedal_off_id = self.time_shift_offset + self.config.num_time_shifts
        self.pedal_on_id = self.pedal_off_id + 1
        self.vocab_size = self.pedal_on_id + 1

        self._id_to_name = self._build_token_names()
        self._name_to_id = {name: idx for idx, name in enumerate(self._id_to_name)}

    def _build_token_names(self) -> list[str]:
        names = ["PAD", "BOS", "EOS"]
        for pitch in range(self.config.min_pitch, self.config.max_pitch + 1):
            names.append(f"NOTE_ON_{pitch}")
        for pitch in range(self.config.min_pitch, self.config.max_pitch + 1):
            names.append(f"NOTE_OFF_{pitch}")
        for vel_bin in range(self.config.num_velocity_bins):
            names.append(f"VELOCITY_{vel_bin}")
        for step in range(1, self.config.num_time_shifts + 1):
            names.append(f"TIME_SHIFT_{step * self.config.time_step_ms}ms")
        names.extend(["PEDAL_OFF", "PEDAL_ON"])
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
    ) -> list[int]:
        """Convert an in-memory mido.MidiFile into a deterministic token ID sequence."""
        # Collect events with quantized integer time steps so simultaneous events
        # follow a canonical order: note_off (0) -> pedal (1) -> note_on (2).
        raw_events: list[tuple[int, int, int, int, int]] = []
        abs_time_sec = 0.0
        event_seq = 0
        min_pitch = self.config.min_pitch
        max_pitch = self.config.max_pitch
        step_ms = self.config.time_step_ms

        for msg in midi:
            abs_time_sec += float(msg.time)
            if msg.is_meta:
                continue

            step = round(abs_time_sec * 1000.0 / step_ms)
            if msg.type == "note_on":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                if msg.velocity == 0:
                    raw_events.append((step, 0, msg.note, event_seq, 0))
                else:
                    raw_events.append((step, 2, msg.note, event_seq, msg.velocity))
                event_seq += 1
            elif msg.type == "note_off":
                if not (min_pitch <= msg.note <= max_pitch):
                    continue
                raw_events.append((step, 0, msg.note, event_seq, 0))
                event_seq += 1
            elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
                pedal_state = 1 if msg.value >= self.config.sustain_threshold else 0
                raw_events.append((step, 1, pedal_state, event_seq, pedal_state))
                event_seq += 1

        raw_events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

        tokens: list[int] = [self.bos_id] if add_bos else []
        current_step = 0
        current_velocity_bin: int | None = None
        sustain_pedal_on = False

        for step, event_kind, key_or_state, _, value in raw_events:
            if event_kind == 1:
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

            pitch_index = key_or_state - min_pitch
            if event_kind == 0:
                tokens.append(self.note_off_offset + pitch_index)
            else:
                vel_bin = self.velocity_to_bin(value)
                if vel_bin != current_velocity_bin:
                    tokens.append(self.velocity_offset + vel_bin)
                    current_velocity_bin = vel_bin
                tokens.append(self.note_on_offset + pitch_index)

        if add_eos:
            tokens.append(self.eos_id)
        return tokens

    def encode_midi_file(
        self,
        midi_path: str | Path,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Load a MIDI file from disk and encode it to token IDs."""
        midi = mido.MidiFile(str(midi_path))
        return self.encode_midi(midi, add_bos=add_bos, add_eos=add_eos)

    def decode_to_midi(self, token_ids: Sequence[int]) -> mido.MidiFile:
        """Decode a token ID sequence into a playable Acoustic Grand Piano MidiFile."""
        midi = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
        track = mido.MidiTrack()
        midi.tracks.append(track)

        track.append(mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US_PER_BEAT, time=0))
        track.append(mido.Message("program_change", program=0, time=0))

        step_ticks = self.config.time_step_ms  # 1 tick == 1 ms at 120 BPM, 500 ticks/beat
        pending_ticks = 0
        current_velocity = self.bin_to_velocity(self.config.num_velocity_bins // 2)
        active_notes: set[int] = set()
        sustain_pedal_on = False

        for raw_token in token_ids:
            token_id = int(raw_token)
            if not (0 <= token_id < self.vocab_size):
                raise ValueError(f"Token ID {token_id} out of range [0, {self.vocab_size})")

            if token_id in (self.pad_id, self.bos_id):
                continue
            if token_id == self.eos_id:
                break

            if self.note_on_offset <= token_id < self.note_off_offset:
                pitch = self.config.min_pitch + (token_id - self.note_on_offset)
                if pitch in active_notes:
                    track.append(mido.Message("note_off", note=pitch, velocity=0, time=pending_ticks))
                    pending_ticks = 0
                track.append(
                    mido.Message(
                        "note_on",
                        note=pitch,
                        velocity=current_velocity,
                        time=pending_ticks,
                    )
                )
                pending_ticks = 0
                active_notes.add(pitch)
            elif self.note_off_offset <= token_id < self.velocity_offset:
                pitch = self.config.min_pitch + (token_id - self.note_off_offset)
                if pitch in active_notes:
                    track.append(mido.Message("note_off", note=pitch, velocity=0, time=pending_ticks))
                    pending_ticks = 0
                    active_notes.remove(pitch)
            elif self.velocity_offset <= token_id < self.time_shift_offset:
                vel_bin = token_id - self.velocity_offset
                current_velocity = self.bin_to_velocity(vel_bin)
            elif self.time_shift_offset <= token_id < self.pedal_off_id:
                shift_steps = (token_id - self.time_shift_offset) + 1
                pending_ticks += shift_steps * step_ticks
            elif token_id == self.pedal_off_id and sustain_pedal_on:
                track.append(
                    mido.Message(
                        "control_change",
                        control=SUSTAIN_CC,
                        value=0,
                        time=pending_ticks,
                    )
                )
                pending_ticks = 0
                sustain_pedal_on = False
            elif token_id == self.pedal_on_id and not sustain_pedal_on:
                track.append(
                    mido.Message(
                        "control_change",
                        control=SUSTAIN_CC,
                        value=127,
                        time=pending_ticks,
                    )
                )
                pending_ticks = 0
                sustain_pedal_on = True

        # Cleanly close any dangling notes and sustain pedal at sequence end.
        for pitch in sorted(active_notes):
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=pending_ticks))
            pending_ticks = 0
        if sustain_pedal_on:
            track.append(
                mido.Message("control_change", control=SUSTAIN_CC, value=0, time=pending_ticks)
            )
            pending_ticks = 0

        track.append(mido.MetaMessage("end_of_track", time=pending_ticks))
        return midi

    def decode_to_file(self, token_ids: Sequence[int], output_path: str | Path) -> Path:
        """Decode a token sequence and save it as a .mid file."""
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        midi = self.decode_to_midi(token_ids)
        midi.save(str(dest))
        return dest

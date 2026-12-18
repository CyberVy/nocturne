"""Unit tests for the transparent solo-piano MIDI event tokenizer."""

from __future__ import annotations

from pathlib import Path

import mido
import pytest

from nocturne.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MIDI_TEMPO_US_PER_BEAT,
    MIDI_TICKS_PER_BEAT,
    PAD_TOKEN_ID,
    PIANO_MAX_PITCH,
    PIANO_MIN_PITCH,
    SUSTAIN_CC,
    PianoTokenizer,
    TokenizerConfig,
)


def _extract_note_and_pedal_events(
    midi: mido.MidiFile,
) -> tuple[list[tuple[float, str, int, int]], list[tuple[float, bool]]]:
    notes: list[tuple[float, str, int, int]] = []
    pedals: list[tuple[float, bool]] = []
    elapsed = 0.0
    for msg in midi:
        elapsed += float(msg.time)
        if msg.type == "note_on" and msg.velocity > 0:
            notes.append((elapsed, "on", msg.note, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            notes.append((elapsed, "off", msg.note, 0))
        elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
            pedals.append((elapsed, msg.value >= 64))
    return notes, pedals


def test_vocab_bounds_special_tokens_and_serialization() -> None:
    tokenizer = PianoTokenizer()

    assert tokenizer.pad_id == PAD_TOKEN_ID == 0
    assert tokenizer.bos_id == BOS_TOKEN_ID == 1
    assert tokenizer.eos_id == EOS_TOKEN_ID == 2
    assert tokenizer.vocab_size == 3 + 88 + 88 + 32 + 100 + 2

    seen_names: set[str] = set()
    for token_id in range(tokenizer.vocab_size):
        name = tokenizer.token_to_name(token_id)
        assert name not in seen_names
        seen_names.add(name)
        assert tokenizer.name_to_token(name) == token_id

    assert tokenizer.token_to_name(0) == "PAD"
    assert tokenizer.token_to_name(1) == "BOS"
    assert tokenizer.token_to_name(2) == "EOS"
    assert tokenizer.token_to_name(tokenizer.note_on_offset) == f"NOTE_ON_{PIANO_MIN_PITCH}"
    assert tokenizer.token_to_name(tokenizer.note_off_offset - 1) == f"NOTE_ON_{PIANO_MAX_PITCH}"
    assert tokenizer.token_to_name(tokenizer.pedal_off_id) == "PEDAL_OFF"
    assert tokenizer.token_to_name(tokenizer.pedal_on_id) == "PEDAL_ON"

    with pytest.raises(ValueError):
        tokenizer.token_to_name(-1)
    with pytest.raises(ValueError):
        tokenizer.token_to_name(tokenizer.vocab_size)

    restored_cfg = TokenizerConfig.from_dict(tokenizer.config.to_dict())
    assert restored_cfg == tokenizer.config


def test_midi_encode_decode_roundtrip_with_pedal_and_long_shift(tmp_path: Path) -> None:
    tokenizer = PianoTokenizer()

    # Build a synthetic piano passage: pedal down, C-major arpeggio across dynamics,
    # a 1.35s gap (requiring >1 TIME_SHIFT token), out-of-range note (ignored), pedal release.
    midi = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US_PER_BEAT, time=0))

    track.append(mido.Message("control_change", control=SUSTAIN_CC, value=127, time=0))
    track.append(mido.Message("note_on", note=60, velocity=64, time=0))
    track.append(mido.Message("note_on", note=15, velocity=80, time=0))  # below A0, ignored
    track.append(mido.Message("note_on", note=64, velocity=96, time=250))  # +250ms
    track.append(mido.Message("note_on", note=60, velocity=0, time=150))  # note_off via vel=0
    track.append(mido.Message("note_off", note=64, velocity=0, time=100))
    track.append(mido.Message("control_change", control=SUSTAIN_CC, value=0, time=1350))  # +1350ms
    track.append(mido.Message("note_on", note=67, velocity=96, time=0))
    track.append(mido.Message("note_off", note=67, velocity=0, time=400))

    tokens = tokenizer.encode_midi(midi)
    assert tokens[0] == BOS_TOKEN_ID
    assert tokens[-1] == EOS_TOKEN_ID
    assert all(0 <= tok < tokenizer.vocab_size for tok in tokens)

    names = [tokenizer.token_to_name(tok) for tok in tokens]
    assert "PEDAL_ON" in names
    assert "PEDAL_OFF" in names
    assert "TIME_SHIFT_1000ms" in names
    assert "TIME_SHIFT_350ms" in names

    # Re-encoding is strictly deterministic.
    assert tokenizer.encode_midi(midi) == tokens

    out_path = tokenizer.decode_to_file(tokens, tmp_path / "roundtrip.mid")
    decoded = mido.MidiFile(str(out_path))
    notes, pedals = _extract_note_and_pedal_events(decoded)

    expected_notes = [
        (0.0, "on", 60),
        (0.25, "on", 64),
        (0.40, "off", 60),
        (0.50, "off", 64),
        (1.85, "on", 67),
        (2.25, "off", 67),
    ]
    assert len(notes) == len(expected_notes)
    for (t_actual, kind_actual, pitch_actual, vel_actual), (t_exp, kind_exp, pitch_exp) in zip(
        notes, expected_notes, strict=True
    ):
        assert kind_actual == kind_exp
        assert pitch_actual == pitch_exp
        assert t_actual == pytest.approx(t_exp, abs=0.01)
        if kind_actual == "on":
            assert 1 <= vel_actual <= 127

    assert len(pedals) == 2
    assert pedals[0][0] == pytest.approx(0.0, abs=0.01)
    assert pedals[0][1] is True
    assert pedals[1][0] == pytest.approx(1.85, abs=0.01)
    assert pedals[1][1] is False

    # Second round-trip after quantization must be exact token-for-token.
    assert tokenizer.encode_midi(decoded) == tokens


def test_decode_handles_dangling_notes_and_duplicate_note_on() -> None:
    tokenizer = PianoTokenizer()
    tokens = [
        BOS_TOKEN_ID,
        tokenizer.name_to_token("PEDAL_ON"),
        tokenizer.name_to_token("NOTE_ON_60"),
        tokenizer.name_to_token("TIME_SHIFT_100ms"),
        tokenizer.name_to_token("NOTE_ON_60"),  # re-triggered without explicit note_off
        tokenizer.name_to_token("NOTE_OFF_72"),  # orphan note_off should be ignored
        tokenizer.name_to_token("TIME_SHIFT_200ms"),
        EOS_TOKEN_ID,
    ]
    decoded = tokenizer.decode_to_midi(tokens)
    notes, pedals = _extract_note_and_pedal_events(decoded)

    # First note_on(60) gets auto-closed before second note_on(60), and closed again at EOS.
    assert [(kind, pitch) for _, kind, pitch, _ in notes] == [
        ("on", 60),
        ("off", 60),
        ("on", 60),
        ("off", 60),
    ]
    assert pedals[-1][1] is False

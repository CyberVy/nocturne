"""Unit tests for uint16 token shards, PianoSequenceDataset, and MAESTRO tokenization."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mido
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from nocturne.data.dataset import (
    SHARD_METADATA_FILENAME,
    PianoSequenceDataset,
    load_dataset_metadata,
    save_dataset_metadata,
    transpose_tokens,
    valid_pitch_shift_bounds,
    write_split_shard,
)
from nocturne.data.maestro import MAESTRO_CSV_NAME, MAESTRO_DIR_NAME
from nocturne.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MIDI_TEMPO_US_PER_BEAT,
    MIDI_TICKS_PER_BEAT,
    PAD_TOKEN_ID,
    PIANO_MAX_PITCH,
    PIANO_MIN_PITCH,
    PianoTokenizer,
)


def _write_mini_shards(
    token_dir: Path,
    tokenizer: PianoTokenizer,
    split_sequences: dict[str, list[list[int]]],
) -> None:
    stats = {}
    for split, sequences in split_sequences.items():
        stats[split] = write_split_shard(
            output_dir=token_dir,
            split=split,
            sequences=sequences,
            vocab_size=tokenizer.vocab_size,
        )
    save_dataset_metadata(token_dir, tokenizer, stats)


def test_uint16_shard_storage_and_metadata_roundtrip(tmp_path: Path) -> None:
    tokenizer = PianoTokenizer()
    train_seqs = [
        [BOS_TOKEN_ID, tokenizer.name_to_token("NOTE_ON_60"), EOS_TOKEN_ID],
        [
            BOS_TOKEN_ID,
            tokenizer.name_to_token("VELOCITY_16"),
            tokenizer.name_to_token("NOTE_ON_64"),
            tokenizer.name_to_token("TIME_SHIFT_100ms"),
            tokenizer.name_to_token("NOTE_OFF_64"),
            EOS_TOKEN_ID,
        ],
    ]
    _write_mini_shards(tmp_path, tokenizer, {"train": train_seqs, "validation": []})

    assert (tmp_path / SHARD_METADATA_FILENAME).is_file()
    tokens_arr = np.load(tmp_path / "train.tokens.npy")
    offsets_arr = np.load(tmp_path / "train.offsets.npy")
    assert tokens_arr.dtype == np.uint16
    assert tokens_arr.tolist() == train_seqs[0] + train_seqs[1]
    assert offsets_arr.dtype == np.int64
    assert offsets_arr.tolist() == [0, 3, 9]

    metadata = load_dataset_metadata(tmp_path)
    assert metadata.vocab_size == tokenizer.vocab_size
    assert metadata.tokenizer_config == tokenizer.config
    assert metadata.splits["train"].num_sequences == 2
    assert metadata.splits["train"].total_tokens == 9
    assert metadata.splits["train"].avg_sequence_length == pytest.approx(4.5)
    assert metadata.splits["train"].min_sequence_length == 3
    assert metadata.splits["train"].max_sequence_length == 6
    assert metadata.splits["validation"].num_sequences == 0
    assert metadata.splits["validation"].total_tokens == 0

    with pytest.raises(ValueError, match="out of range"):
        write_split_shard(tmp_path, "test", [[BOS_TOKEN_ID, tokenizer.vocab_size]], tokenizer.vocab_size)


def test_chunk_slicing_one_token_shift_and_padding_eos_handling(tmp_path: Path) -> None:
    tokenizer = PianoTokenizer()
    t1 = tokenizer.name_to_token("NOTE_ON_60")
    t2 = tokenizer.name_to_token("TIME_SHIFT_100ms")
    t3 = tokenizer.name_to_token("NOTE_OFF_60")
    t4 = tokenizer.name_to_token("NOTE_ON_64")
    t5 = tokenizer.name_to_token("NOTE_OFF_64")

    # Sequence 0 (len 6, context_length 4 -> 2 chunks: full 4-token chunk + padded tail with EOS)
    # Sequence 1 (len 5, context_length 4 -> 1 exact chunk ending on EOS, no padding)
    # Sequence 2 (len 2, context_length 4 -> 1 padded chunk [BOS]->[EOS])
    # Sequence 3 (len 1 -> skipped, no input->target transition)
    sequences = [
        [BOS_TOKEN_ID, t1, t2, t3, t4, EOS_TOKEN_ID],
        [BOS_TOKEN_ID, t1, t2, t5, EOS_TOKEN_ID],
        [BOS_TOKEN_ID, EOS_TOKEN_ID],
        [BOS_TOKEN_ID],
    ]
    _write_mini_shards(tmp_path, tokenizer, {"train": sequences})

    dataset = PianoSequenceDataset(tmp_path, split="train", context_length=4)
    assert len(dataset) == 4
    assert dataset.num_sequences == 4
    assert dataset.total_tokens == 14

    x0, y0 = dataset[0]
    assert x0.dtype == torch.long and y0.dtype == torch.long
    assert x0.tolist() == [BOS_TOKEN_ID, t1, t2, t3]
    assert y0.tolist() == [t1, t2, t3, t4]

    x1, y1 = dataset[1]
    assert x1.tolist() == [t4, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]
    assert y1.tolist() == [EOS_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]

    x2, y2 = dataset[2]
    assert x2.tolist() == [BOS_TOKEN_ID, t1, t2, t5]
    assert y2.tolist() == [t1, t2, t5, EOS_TOKEN_ID]

    x3, y3 = dataset[3]
    assert x3.tolist() == [BOS_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]
    assert y3.tolist() == [EOS_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID, PAD_TOKEN_ID]

    # Overlapping stride=2 on Sequence 0 stops once the window reaches EOS.
    overlap_ds = PianoSequenceDataset(tmp_path, split="train", context_length=4, stride=2)
    assert len(overlap_ds) == 4
    ox0, oy0 = overlap_ds[0]
    ox1, oy1 = overlap_ds[1]
    assert ox0.tolist() == [BOS_TOKEN_ID, t1, t2, t3]
    assert oy0.tolist() == [t1, t2, t3, t4]
    assert ox1.tolist() == [t2, t3, t4, PAD_TOKEN_ID]
    assert oy1.tolist() == [t3, t4, EOS_TOKEN_ID, PAD_TOKEN_ID]

    # Verify batching via PyTorch DataLoader.
    batch_x, batch_y = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    assert batch_x.shape == (2, 4)
    assert batch_y.shape == (2, 4)


def test_pitch_shift_bounds_and_transposition_preserves_non_note_tokens() -> None:
    tokenizer = PianoTokenizer()
    seq = np.array(
        [
            BOS_TOKEN_ID,
            tokenizer.name_to_token("PEDAL_ON"),
            tokenizer.name_to_token("VELOCITY_12"),
            tokenizer.name_to_token("NOTE_ON_60"),
            tokenizer.name_to_token("TIME_SHIFT_200ms"),
            tokenizer.name_to_token("NOTE_OFF_60"),
            tokenizer.name_to_token("PEDAL_OFF"),
            EOS_TOKEN_ID,
        ],
        dtype=np.int64,
    )

    assert valid_pitch_shift_bounds(seq, max_shift=6, tokenizer=tokenizer) == (-6, 6)
    shifted = transpose_tokens(seq, semitones=4, tokenizer=tokenizer)
    assert shifted[0] == BOS_TOKEN_ID
    assert shifted[1] == tokenizer.name_to_token("PEDAL_ON")
    assert shifted[2] == tokenizer.name_to_token("VELOCITY_12")
    assert shifted[3] == tokenizer.name_to_token("NOTE_ON_64")
    assert shifted[4] == tokenizer.name_to_token("TIME_SHIFT_200ms")
    assert shifted[5] == tokenizer.name_to_token("NOTE_OFF_64")
    assert shifted[6] == tokenizer.name_to_token("PEDAL_OFF")
    assert shifted[7] == EOS_TOKEN_ID

    # Boundary pitches (A0 + 2 and C8 - 1) clamp safe transposition range to [-2, +1].
    edge_seq = np.array(
        [
            tokenizer.name_to_token(f"NOTE_ON_{PIANO_MIN_PITCH + 2}"),
            tokenizer.name_to_token(f"NOTE_OFF_{PIANO_MAX_PITCH - 1}"),
        ],
        dtype=np.int64,
    )
    assert valid_pitch_shift_bounds(edge_seq, max_shift=6, tokenizer=tokenizer) == (-2, 1)

    with pytest.raises(ValueError, match="outside piano range"):
        transpose_tokens(edge_seq, semitones=-3, tokenizer=tokenizer)
    with pytest.raises(ValueError, match="outside piano range"):
        transpose_tokens(edge_seq, semitones=2, tokenizer=tokenizer)


def test_pitch_augmentation_applies_only_to_train_split(tmp_path: Path) -> None:
    tokenizer = PianoTokenizer()
    base_seq = [
        BOS_TOKEN_ID,
        tokenizer.name_to_token("VELOCITY_20"),
        tokenizer.name_to_token("NOTE_ON_60"),
        tokenizer.name_to_token("TIME_SHIFT_150ms"),
        tokenizer.name_to_token("NOTE_OFF_60"),
        tokenizer.name_to_token("PEDAL_ON"),
        EOS_TOKEN_ID,
    ]
    _write_mini_shards(
        tmp_path,
        tokenizer,
        {"train": [base_seq], "validation": [base_seq], "test": [base_seq]},
    )

    train_ds = PianoSequenceDataset(
        tmp_path, split="train", context_length=6, pitch_shift_range=6, seed=7
    )
    val_ds = PianoSequenceDataset(
        tmp_path, split="validation", context_length=6, pitch_shift_range=6, seed=7
    )
    test_ds = PianoSequenceDataset(
        tmp_path, split="test", context_length=6, pitch_shift_range=6, seed=7
    )

    assert train_ds.pitch_shift_range == 6
    assert val_ds.pitch_shift_range == 0
    assert test_ds.pitch_shift_range == 0

    # Train split draws varied valid transpositions while keeping input/target shift consistent.
    observed_deltas: set[int] = set()
    for _ in range(25):
        x, y = train_ds[0]
        assert x[0].item() == BOS_TOKEN_ID
        assert x[1].item() == tokenizer.name_to_token("VELOCITY_20")
        assert x[3].item() == tokenizer.name_to_token("TIME_SHIFT_150ms")
        assert x[5].item() == tokenizer.name_to_token("PEDAL_ON")
        assert y[5].item() == EOS_TOKEN_ID

        # Input/target 1-token alignment holds on the transposed sequence.
        assert torch.equal(x[1:], y[:-1])

        delta_on = x[2].item() - base_seq[2]
        delta_off = x[4].item() - base_seq[4]
        assert delta_on == delta_off
        assert -6 <= delta_on <= 6
        observed_deltas.add(delta_on)

    assert any(delta != 0 for delta in observed_deltas)

    # Validation and test splits must NEVER transpose, even when pitch_shift_range > 0 is passed.
    expected_x = torch.tensor(base_seq[:-1], dtype=torch.long)
    expected_y = torch.tensor(base_seq[1:], dtype=torch.long)
    for split_ds in (val_ds, test_ds):
        for _ in range(10):
            x, y = split_ds[0]
            assert torch.equal(x, expected_x)
            assert torch.equal(y, expected_y)


def _create_sample_midi(path: Path, pitch: int) -> None:
    midi = mido.MidiFile(ticks_per_beat=MIDI_TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=MIDI_TEMPO_US_PER_BEAT, time=0))
    track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
    track.append(mido.Message("note_off", note=pitch, velocity=0, time=200))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(path))


def test_tokenize_maestro_script_end_to_end(tmp_path: Path) -> None:
    maestro_root = tmp_path / "maestro" / MAESTRO_DIR_NAME
    maestro_root.mkdir(parents=True)
    _create_sample_midi(maestro_root / "2018/train_a.midi", pitch=60)
    _create_sample_midi(maestro_root / "2017/val_a.midi", pitch=64)
    _create_sample_midi(maestro_root / "2016/test_a.midi", pitch=67)

    csv_content = (
        "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration\n"
        '"Chopin","Piece A",train,2018,2018/train_a.midi,2018/train_a.wav,1.0\n'
        '"Liszt","Piece B",validation,2017,2017/val_a.midi,2017/val_a.wav,1.0\n'
        '"Debussy","Piece C",test,2016,2016/test_a.midi,2016/test_a.wav,1.0\n'
    )
    (maestro_root / MAESTRO_CSV_NAME).write_text(csv_content, encoding="utf-8")

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "tokenize_maestro.py"
    spec = importlib.util.spec_from_file_location("tokenize_maestro_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    output_dir = tmp_path / "tokens"
    exit_code = module.main(["--data-dir", str(tmp_path / "maestro"), "--output-dir", str(output_dir)])
    assert exit_code == 0

    metadata = load_dataset_metadata(output_dir)
    assert set(metadata.splits.keys()) == {"train", "validation", "test"}
    for split in ("train", "validation", "test"):
        ds = PianoSequenceDataset(output_dir, split=split, context_length=8)
        assert ds.num_sequences == 1
        assert len(ds) == 1
        x, y = ds[0]
        assert x.shape == (8,)
        assert y.shape == (8,)
        assert x[0].item() == BOS_TOKEN_ID
        assert EOS_TOKEN_ID in y.tolist()

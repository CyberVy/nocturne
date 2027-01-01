"""Black-box E2E CLI pipeline tests for Nocturne v3 (vocab_size=262 / 288):
tokenize -> train (257 --no-length-tokens) -> auto-resume -> export -> warm-start
(257 -> 262 with LENGTH_* & balanced composer sampling; 262 -> 288 with 6-group musical
profile tokens) -> generate (80-composer transliterations, batched KV-cache/CFG/DRY/
prompt-midi/target-duration/profile conditioning) -> evaluate -> DPO, plus multi-corpus
preparation (MAESTRO + ATEPP + Aria) and progressive RoPE context extension.
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import mido
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(script_rel_path: str, *args: str) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / script_rel_path), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Command failed ({script_rel_path}, rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return proc


def _write_piano_midi(path: Path, pitches: tuple[int, ...]) -> None:
    midi = mido.MidiFile(ticks_per_beat=500)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    track.append(mido.Message("control_change", control=64, value=127, time=0))
    for pitch in pitches:
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=40))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=120))
    track.append(mido.Message("control_change", control=64, value=0, time=20))
    track.append(mido.MetaMessage("end_of_track", time=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(path))


def _create_mini_maestro(root: Path) -> Path:
    maestro_dir = root / "maestro-v3.0.0"
    maestro_dir.mkdir(parents=True)

    tracks = [
        (
            "Frédéric Chopin",
            "Train A",
            "train",
            2018,
            "2018/train_a.midi",
            (60, 64, 67, 72, 67, 64, 60, 55),
        ),
        (
            "Frédéric Chopin",
            "Train B",
            "train",
            2018,
            "2018/train_b.midi",
            (62, 65, 69, 74, 69, 65, 62, 57),
        ),
        (
            "Pyotr Ilyich Tschaikowsky",
            "Train C",
            "train",
            2017,
            "2017/train_c.midi",
            (64, 68, 71, 76, 71, 68, 64, 59),
        ),
        (
            "Obscure Anonymous Composer",
            "Train D",
            "train",
            2017,
            "2017/train_d.midi",
            (65, 69, 72, 77, 72, 69, 65, 60),
        ),
        (
            "Alexander Skryabin",
            "Val A",
            "validation",
            2016,
            "2016/val_a.midi",
            (60, 63, 67, 70, 67, 63, 60, 55),
        ),
        (
            "Camille Saint-Saëns",
            "Val B",
            "validation",
            2016,
            "2016/val_b.midi",
            (62, 66, 69, 74, 69, 66, 62, 57),
        ),
        (
            "Maurice Ravel",
            "Test A",
            "test",
            2015,
            "2015/test_a.midi",
            (60, 62, 64, 67, 69, 72, 74, 76),
        ),
    ]

    csv_lines = [
        "canonical_composer,canonical_title,split,year,midi_filename,audio_filename,duration"
    ]
    for composer, title, split, year, rel_midi, pitches in tracks:
        _write_piano_midi(maestro_dir / rel_midi, pitches)
        rel_wav = rel_midi.replace(".midi", ".wav")
        csv_lines.append(f'"{composer}","{title}",{split},{year},{rel_midi},{rel_wav},2.0')

    (maestro_dir / "maestro-v3.0.0.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
    return root


def _assert_valid_midi(path: Path, *, require_notes: bool = False) -> None:
    assert path.is_file() and path.stat().st_size > 0
    midi = mido.MidiFile(str(path))
    assert len(midi.tracks) >= 1
    note_ons = [msg for msg in midi.tracks[0] if msg.type == "note_on" and msg.velocity > 0]
    note_offs = [
        msg
        for msg in midi.tracks[0]
        if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0)
    ]
    assert len(note_ons) == len(note_offs)
    if require_notes:
        assert len(note_ons) >= 1


def test_v3_cli_pipeline_tokenize_train_resume_export_generate_evaluate_dpo(
    tmp_path: Path,
) -> None:
    maestro_root = _create_mini_maestro(tmp_path / "maestro")
    token_dir = tmp_path / "tokens_v3"
    ckpt_dir = tmp_path / "checkpoints_v3_257"

    # 1) Tokenize MAESTRO splits into v3 shards (vocab_size=262, Top-80 + transliteration +
    #    unmapped -> STYLE_UNCOND).
    _run_cli(
        "scripts/tokenize_maestro.py",
        "--data-dir",
        str(maestro_root),
        "--output-dir",
        str(token_dir),
    )
    meta_path = token_dir / "metadata.json"
    assert meta_path.is_file()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["format_version"] == "v3"
    assert meta["vocab_size"] == 262
    assert meta["tokenizer_config"]["version"] == "v3"
    assert meta["tokenizer_config"]["include_length_tokens"] is True
    assert meta["tokenizer_config"]["num_duration_bins"] == 32
    assert meta["tokenizer_config"]["num_velocity_bins"] == 16
    assert len(meta["tokenizer_config"]["time_shift_bins_ms"]) == 35
    assert (token_dir / "train.styles.npy").is_file()
    assert meta["splits"]["train"]["style_counts"] == {
        "COMPOSER_CHOPIN": 2,
        "COMPOSER_TCHAIKOVSKY": 1,
        "STYLE_UNCOND": 1,
    }
    assert meta["splits"]["validation"]["style_counts"] == {
        "COMPOSER_SCRIABIN": 1,
        "COMPOSER_SAINT_SAENS": 1,
    }
    assert meta["splits"]["test"]["style_counts"] == {"COMPOSER_RAVEL": 1}

    # 2) Train 257-vocab v3 model (--no-length-tokens) with --random-crop, --time-stretch-range,
    #    --style-dropout-prob, --composer-sampling balanced, and --gradient-checkpointing on CPU.
    common_train_args = [
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(ckpt_dir),
        "--preset",
        "medium",
        "--d-model",
        "64",
        "--n-heads",
        "4",
        "--n-layers",
        "2",
        "--d-ff",
        "128",
        "--context-length",
        "32",
        "--no-length-tokens",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--bos-sample-prob",
        "0.1",
        "--eos-sample-prob",
        "0.1",
        "--time-stretch-range",
        "0.05",
        "--style-dropout-prob",
        "0.15",
        "--gradient-checkpointing",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--log-interval",
        "1",
        "--save-interval",
        "2",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    ]
    train_proc = _run_cli("scripts/train.py", *common_train_args, "--max-steps", "2")
    assert "final_step=2" in train_proc.stdout
    assert "length=off" in train_proc.stdout
    assert "composer_sampling=balanced(max_uncond=0.25)" in train_proc.stdout
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"
    best_inf_ckpt = ckpt_dir / "best_inference.pt"
    assert latest_ckpt.is_file()
    assert best_ckpt.is_file()
    assert best_inf_ckpt.is_file()
    assert (ckpt_dir / "metrics.jsonl").is_file()
    assert best_inf_ckpt.stat().st_size < best_ckpt.stat().st_size

    ckpt_257_payload = torch.load(best_inf_ckpt, map_location="cpu", weights_only=False)
    assert ckpt_257_payload["model_config"]["vocab_size"] == 257
    assert ckpt_257_payload["tokenizer_config"]["include_length_tokens"] is False

    # 3) Auto-resume from latest.pt without explicit --resume.
    resume_proc = _run_cli(
        "scripts/train.py",
        *common_train_args,
        "--auto-resume",
        "--max-steps",
        "4",
    )
    assert "final_step=4" in resume_proc.stdout

    # 4) Standalone compact FP16 weight export CLI + warm-start vocab expansion 257 -> 262
    #    (default v3 LENGTH_* enabled + balanced composer sampling).
    exported_ckpt = tmp_path / "exported_257_fp16.pt"
    _run_cli(
        "scripts/export_weights.py",
        "--checkpoint",
        str(best_ckpt),
        "--output",
        str(exported_ckpt),
        "--dtype",
        "fp16",
    )
    assert exported_ckpt.is_file()
    assert exported_ckpt.stat().st_size < best_ckpt.stat().st_size

    warm_dir = tmp_path / "checkpoints_warm_262"
    warm_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(warm_dir),
        "--init-from",
        str(exported_ckpt),
        "--context-length",
        "32",
        "--length-dropout-prob",
        "0.15",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--bos-sample-prob",
        "0.10",
        "--eos-sample-prob",
        "0.15",
        "--max-piece-tokens",
        "100",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--log-interval",
        "1",
        "--save-interval",
        "2",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "Warm-starting weights" in warm_proc.stdout
    assert "vocab_ext=257->262" in warm_proc.stdout
    assert "composer_sampling=balanced(max_uncond=0.25)" in warm_proc.stdout
    assert "steps=0->2" in warm_proc.stdout
    assert "final_step=2" in warm_proc.stdout
    assert (warm_dir / "latest.pt").is_file()
    v3_inf_ckpt = warm_dir / "best_inference.pt"
    assert v3_inf_ckpt.is_file()

    v3_payload = torch.load(v3_inf_ckpt, map_location="cpu", weights_only=False)
    assert v3_payload["model_config"]["vocab_size"] == 262
    assert v3_payload["tokenizer_config"]["version"] == "v3"
    assert v3_payload["tokenizer_config"]["include_length_tokens"] is True

    # --resume and --init-from remain mutually exclusive.
    conflict_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--token-dir",
            str(token_dir),
            "--output-dir",
            str(warm_dir),
            "--resume",
            str(latest_ckpt),
            "--init-from",
            str(exported_ckpt),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert conflict_proc.returncode != 0

    # 5) Unconditional multi-sample generation on 262-vocab checkpoint with KV cache,
    #    sliding-window reset (max_new_tokens=40 > context_length=32), and sampling guards.
    gen_dir = tmp_path / "v3_out"
    gen_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(v3_inf_ckpt),
        "--output",
        str(gen_dir),
        "--num-samples",
        "2",
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--style",
        "uncond",
        "--cfg-scale",
        "1.0",
        "--temperature",
        "0.9",
        "--top-p",
        "0.95",
        "--repetition-penalty",
        "1.15",
        "--repetition-window",
        "32",
        "--max-consecutive-time-shifts",
        "3",
        "--seed",
        "19",
        "--device",
        "cpu",
    )
    assert "tok/s" in gen_proc.stdout
    assert "style=STYLE_UNCOND" in gen_proc.stdout
    assert "length=LENGTH_UNSPEC" in gen_proc.stdout
    for idx in range(2):
        _assert_valid_midi(gen_dir / f"sample_{idx:03d}.mid")

    # 6) Top-80 composer --style transliterations (Tschaikowsky, Skryabin, Saint-Saëns) +
    #    unknown -> STYLE_UNCOND, --length, --target-duration-sec, and CFG past max_seq_len.
    tchaik_out = gen_dir / "tchaikovsky_cfg.mid"
    tchaik_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(v3_inf_ckpt),
        "--output",
        str(tchaik_out),
        "--max-new-tokens",
        "40",
        "--min-new-tokens",
        "10",
        "--style",
        "Tschaikowsky",
        "--length",
        "short",
        "--cfg-scale",
        "1.8",
        "--temperature",
        "0.9",
        "--top-p",
        "0.95",
        "--repetition-penalty",
        "1.15",
        "--max-consecutive-time-shifts",
        "3",
        "--seed",
        "23",
        "--device",
        "cpu",
    )
    assert "style=COMPOSER_TCHAIKOVSKY" in tchaik_proc.stdout
    assert "length=LENGTH_SHORT" in tchaik_proc.stdout
    assert "cfg_scale=1.8" in tchaik_proc.stdout
    _assert_valid_midi(tchaik_out)

    for style_input, expected_style, out_name in (
        ("Skryabin", "COMPOSER_SCRIABIN", "scriabin.mid"),
        ("Saint-Saëns", "COMPOSER_SAINT_SAENS", "saint_saens.mid"),
        ("Nonexistent Composer", "STYLE_UNCOND", "unknown_uncond.mid"),
    ):
        style_out = tmp_path / out_name
        style_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(v3_inf_ckpt),
            "--output",
            str(style_out),
            "--style",
            style_input,
            "--length",
            "medium",
            "--max-new-tokens",
            "12",
            "--no-eos",
            "--seed",
            "9",
            "--device",
            "cpu",
        )
        assert f"style={expected_style}" in style_proc.stdout
        assert "length=LENGTH_MEDIUM" in style_proc.stdout
        _assert_valid_midi(style_out)

    # 7) Prompt-MIDI continuation with style + --length + CFG, plus generation from
    #    257-vocab (--no-length-tokens) checkpoint (and clean rejection of --length on 257).
    motif_path = tmp_path / "motif.mid"
    _write_piano_midi(motif_path, (60, 64, 67, 72))
    cont_out = tmp_path / "continuation_saint_saens.mid"
    cont_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(v3_inf_ckpt),
        "--prompt-midi",
        str(motif_path),
        "--prompt-max-tokens",
        "8",
        "--style",
        "Saint-Saëns",
        "--length",
        "short",
        "--cfg-scale",
        "1.5",
        "--output",
        str(cont_out),
        "--max-new-tokens",
        "16",
        "--min-new-tokens",
        "4",
        "--seed",
        "11",
        "--device",
        "cpu",
    )
    assert "style=COMPOSER_SAINT_SAENS" in cont_proc.stdout
    assert "length=LENGTH_SHORT" in cont_proc.stdout
    _assert_valid_midi(cont_out, require_notes=True)

    ckpt_257_out = tmp_path / "v3_257.mid"
    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(exported_ckpt),
        "--output",
        str(ckpt_257_out),
        "--style",
        "chopin",
        "--cfg-scale",
        "1.4",
        "--max-new-tokens",
        "12",
        "--no-eos",
        "--seed",
        "7",
        "--device",
        "cpu",
    )
    _assert_valid_midi(ckpt_257_out)

    bad_len_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/generate.py"),
            "--checkpoint",
            str(exported_ckpt),
            "--output",
            str(tmp_path / "bad_len.mid"),
            "--length",
            "medium",
            "--max-new-tokens",
            "8",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_len_proc.returncode != 0
    assert "LENGTH_*" in bad_len_proc.stderr

    # 8) Verify batched (--num-samples 2) KV-cache vs --no-cache greedy parity under CFG +
    #    LENGTH_* across a sliding-window reset (max_new_tokens=40 > ctx=32), AND verify
    #    --prompt-midi + --target-duration-sec KV-cache vs --no-cache parity.
    cached_batch_dir = tmp_path / "batched_cfg_cached"
    uncached_batch_dir = tmp_path / "batched_cfg_uncached"
    for out_dir, extra in ((cached_batch_dir, ()), (uncached_batch_dir, ("--no-cache",))):
        _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(v3_inf_ckpt),
            "--output",
            str(out_dir),
            "--num-samples",
            "2",
            "--style",
            "chopin",
            "--length",
            "short",
            "--cfg-scale",
            "1.75",
            "--max-new-tokens",
            "40",
            "--no-eos",
            "--temperature",
            "0.0",
            "--device",
            "cpu",
            *extra,
        )
    for idx in range(2):
        assert (cached_batch_dir / f"sample_{idx:03d}.mid").read_bytes() == (
            uncached_batch_dir / f"sample_{idx:03d}.mid"
        ).read_bytes()

    dur_cached_mid = tmp_path / "greedy_dur_cached.mid"
    dur_uncached_mid = tmp_path / "greedy_dur_uncached.mid"
    for out_path, extra in ((dur_cached_mid, ()), (dur_uncached_mid, ("--no-cache",))):
        dur_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(v3_inf_ckpt),
            "--prompt-midi",
            str(motif_path),
            "--prompt-max-tokens",
            "12",
            "--output",
            str(out_path),
            "--style",
            "chopin",
            "--target-duration-sec",
            "1.5",
            "--cfg-scale",
            "1.75",
            "--max-new-tokens",
            "40",
            "--no-eos",
            "--temperature",
            "0.0",
            "--device",
            "cpu",
            *extra,
        )
        assert "length=LENGTH_SHORT" in dur_proc.stdout
        assert "target_duration_sec=1.5" in dur_proc.stdout
    assert dur_cached_mid.read_bytes() == dur_uncached_mid.read_bytes()

    # 9) Evaluate generated MIDI batch via CLI (table + JSON report).
    report_path = tmp_path / "metrics_report.json"
    eval_proc = _run_cli(
        "scripts/evaluate_midi.py",
        str(gen_dir),
        "--json-out",
        str(report_path),
    )
    assert "SUMMARY" in eval_proc.stdout
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["file_count"] == 3
    assert len(report["files"]) == 3
    for entry in report["files"]:
        for key in (
            "note_count",
            "duration_sec",
            "onset_count",
            "onset_rate",
            "mean_chord_size",
            "multi_onset_ratio",
            "chord_ge3_ratio",
            "top_voice_vel_lead",
            "top_voice_repeat_ratio",
            "mean_velocity",
            "velocity_std",
            "mean_pitch",
            "silence_ratio",
            "max_internal_silence_sec",
            "pitch_class_entropy",
            "energy_arc",
            "energy_segments",
            "silence_loop_flag",
            "repeated_pattern_flag",
        ):
            assert key in entry

    # 10) Black-box CPU DPO alignment pipeline on v3 262-vocab checkpoint:
    #     build_dpo_pairs -> verify v3 LENGTH_* prefix -> train_dpo -> generate.
    dpo_pairs_pt = tmp_path / "dpo_pairs" / "pairs.pt"
    pairs_proc = _run_cli(
        "scripts/build_dpo_pairs.py",
        "--checkpoint",
        str(v3_inf_ckpt),
        "--output",
        str(dpo_pairs_pt),
        "--styles",
        "chopin",
        "--prompt-midis",
        str(motif_path),
        "--prompt-styles",
        "Tschaikowsky",
        "--target-durations",
        "1.5",
        "--num-candidates",
        "3",
        "--min-margin",
        "0.0",
        "--max-new-tokens",
        "20",
        "--min-new-tokens",
        "4",
        "--prompt-max-tokens",
        "8",
        "--temperature",
        "0.95",
        "--cfg-scale",
        "1.3",
        "--seed",
        "31",
        "--device",
        "cpu",
    )
    assert "saved" in pairs_proc.stdout
    assert dpo_pairs_pt.is_file()
    assert dpo_pairs_pt.with_suffix(".jsonl").is_file()

    # Verify saved pairs carry v3 tokenizer_config and [STYLE, LENGTH_SHORT, BOS, ...] prefixes.
    pairs_payload = torch.load(dpo_pairs_pt, map_location="cpu", weights_only=False)
    assert pairs_payload["tokenizer_config"]["version"] == "v3"
    assert pairs_payload["tokenizer_config"]["include_length_tokens"] is True
    assert len(pairs_payload["pairs"]) >= 1
    for pair in pairs_payload["pairs"]:
        assert pair["prompt_len"] >= 3
        for seq_key in ("chosen_tokens", "rejected_tokens"):
            seq = pair[seq_key]
            assert 3 <= seq[0] <= 83  # STYLE_*
            assert seq[1] == 258  # LENGTH_SHORT (1.5s < 180s)
            assert seq[2] == 1  # BOS

    dpo_ckpt_dir = tmp_path / "checkpoints_dpo"
    dpo_proc = _run_cli(
        "scripts/train_dpo.py",
        "--init-from",
        str(v3_inf_ckpt),
        "--pairs",
        str(dpo_pairs_pt),
        "--output-dir",
        str(dpo_ckpt_dir),
        "--beta",
        "0.1",
        "--nll-weight",
        "0.05",
        "--lr",
        "5e-5",
        "--min-lr",
        "5e-6",
        "--warmup-steps",
        "1",
        "--batch-size",
        "1",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--gradient-checkpointing",
        "--val-token-dir",
        str(token_dir),
        "--val-max-batches",
        "2",
        "--eval-interval",
        "2",
        "--log-interval",
        "1",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "final_step=2" in dpo_proc.stdout
    dpo_inf_ckpt = dpo_ckpt_dir / "best_inference.pt"
    assert dpo_inf_ckpt.is_file()
    assert (dpo_ckpt_dir / "metrics.jsonl").is_file()
    dpo_payload = torch.load(dpo_inf_ckpt, map_location="cpu", weights_only=False)
    assert dpo_payload["model_config"]["vocab_size"] == 262
    assert dpo_payload["tokenizer_config"]["include_length_tokens"] is True

    dpo_gen_mid = tmp_path / "dpo_generated.mid"
    dpo_gen_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(dpo_inf_ckpt),
        "--output",
        str(dpo_gen_mid),
        "--style",
        "chopin",
        "--target-duration-sec",
        "1.5",
        "--cfg-scale",
        "1.3",
        "--max-new-tokens",
        "20",
        "--seed",
        "17",
        "--device",
        "cpu",
    )
    assert "style=COMPOSER_CHOPIN" in dpo_gen_proc.stdout
    assert "length=LENGTH_SHORT" in dpo_gen_proc.stdout
    _assert_valid_midi(dpo_gen_mid)


def test_long_context_rope_extension_and_sampling_guards_e2e(tmp_path: Path) -> None:
    """Black-box CLI test: 257-vocab base -> Stage 1 (262 LENGTH_*, ctx 32->64, theta=50k)
    -> Stage 2 (ctx 64->128, theta=300k, balanced sampling) -> constant/decaying CFG +
    dual-stream DRY KV-cache parity + eval_suite.py forwarding.
    """
    maestro_root = _create_mini_maestro(tmp_path / "maestro")
    token_dir = tmp_path / "tokens_v3"
    _run_cli(
        "scripts/tokenize_maestro.py",
        "--data-dir",
        str(maestro_root),
        "--output-dir",
        str(token_dir),
    )

    # 1) Train a compact 257-vocab base checkpoint (--no-length-tokens) at ctx=32.
    base_dir = tmp_path / "ckpt_base_257"
    _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(base_dir),
        "--preset",
        "small",
        "--d-model",
        "64",
        "--n-heads",
        "4",
        "--n-layers",
        "2",
        "--d-ff",
        "128",
        "--context-length",
        "32",
        "--no-length-tokens",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    base_inf = base_dir / "best_inference.pt"
    assert base_inf.is_file()
    base_payload = torch.load(base_inf, map_location="cpu", weights_only=False)
    assert base_payload["model_config"]["vocab_size"] == 257
    assert base_payload["model_config"]["max_seq_len"] == 32
    assert base_payload["tokenizer_config"]["include_length_tokens"] is False

    # 2) Stage 1: warm-start 257 -> 262 (default LENGTH_*), extend ctx 32 -> 64, theta 10k -> 50k.
    stage1_dir = tmp_path / "ckpt_stage1_len"
    stage1_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(stage1_dir),
        "--init-from",
        str(base_inf),
        "--context-length",
        "64",
        "--rope-theta",
        "50000",
        "--length-dropout-prob",
        "0.15",
        "--piece-sampling",
        "balanced",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--bos-sample-prob",
        "0.15",
        "--eos-sample-prob",
        "0.15",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "vocab_ext=257->262" in stage1_proc.stdout
    assert "max_seq_len=32->64" in stage1_proc.stdout
    assert "rope_theta=10000->50000" in stage1_proc.stdout
    assert "sampling=balanced" in stage1_proc.stdout
    assert "composer_sampling=balanced(max_uncond=0.25)" in stage1_proc.stdout
    stage1_inf = stage1_dir / "best_inference.pt"
    assert stage1_inf.is_file()
    s1_payload = torch.load(stage1_inf, map_location="cpu", weights_only=False)
    assert s1_payload["model_config"]["vocab_size"] == 262
    assert s1_payload["model_config"]["max_seq_len"] == 64
    assert s1_payload["model_config"]["rope_theta"] == 50000.0
    assert s1_payload["tokenizer_config"]["include_length_tokens"] is True

    # 3) Stage 2: continue extending ctx 64 -> 128, theta 50k -> 300k from Stage 1.
    stage2_dir = tmp_path / "ckpt_stage2_len"
    stage2_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(stage2_dir),
        "--init-from",
        str(stage1_inf),
        "--context-length",
        "128",
        "--rope-theta",
        "300000",
        "--piece-sampling",
        "balanced",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "max_seq_len=64->128" in stage2_proc.stdout
    assert "rope_theta=50000->300000" in stage2_proc.stdout
    stage2_inf = stage2_dir / "best_inference.pt"
    assert stage2_inf.is_file()
    s2_payload = torch.load(stage2_inf, map_location="cpu", weights_only=False)
    assert s2_payload["model_config"]["vocab_size"] == 262
    assert s2_payload["model_config"]["max_seq_len"] == 128
    assert s2_payload["model_config"]["rope_theta"] == 300000.0

    # 4) Single-window KV-cached vs uncached greedy parity with static LENGTH_MEDIUM + constant CFG.
    cached_mid = tmp_path / "len_cached.mid"
    uncached_mid = tmp_path / "len_uncached.mid"
    for out_path, extra in ((cached_mid, ()), (uncached_mid, ("--no-cache",))):
        gen_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(stage2_inf),
            "--output",
            str(out_path),
            "--style",
            "chopin",
            "--length",
            "medium",
            "--cfg-scale",
            "1.5",
            "--max-new-tokens",
            "80",
            "--no-eos",
            "--temperature",
            "0.0",
            "--device",
            "cpu",
            *extra,
        )
        assert "length=LENGTH_MEDIUM" in gen_proc.stdout
        _assert_valid_midi(out_path)
    assert cached_mid.read_bytes() == uncached_mid.read_bytes()

    # 5) Verify prefix-only decaying CFG (--cfg-max-tokens) KV-cache vs --no-cache parity.
    cfg_cached_mid = tmp_path / "pcfg_cached.mid"
    cfg_uncached_mid = tmp_path / "pcfg_uncached.mid"
    for out_path, extra in ((cfg_cached_mid, ()), (cfg_uncached_mid, ("--no-cache",))):
        pcfg_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(stage2_inf),
            "--output",
            str(out_path),
            "--style",
            "Skryabin",
            "--length",
            "medium",
            "--cfg-scale",
            "1.4",
            "--cfg-max-tokens",
            "12",
            "--max-new-tokens",
            "48",
            "--no-eos",
            "--temperature",
            "0.0",
            "--device",
            "cpu",
            *extra,
        )
        assert "style=COMPOSER_SCRIABIN" in pcfg_proc.stdout
        assert "length=LENGTH_MEDIUM" in pcfg_proc.stdout
        assert "cfg_scale=1.4->1.0@12" in pcfg_proc.stdout
        _assert_valid_midi(out_path)
    assert cfg_cached_mid.read_bytes() == cfg_uncached_mid.read_bytes()

    # 6) Verify dual-stream DRY anti-loop CLI flags maintain exact KV-cache vs --no-cache
    #    parity under prefix-only decaying CFG, and verify eval_suite.py forwards
    #    --min-new-tokens and DRY overrides into metrics_report.json.
    dry_cached_mid = tmp_path / "dry_cached.mid"
    dry_uncached_mid = tmp_path / "dry_uncached.mid"
    for out_path, extra in ((dry_cached_mid, ()), (dry_uncached_mid, ("--no-cache",))):
        dry_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(stage2_inf),
            "--output",
            str(out_path),
            "--style",
            "chopin",
            "--length",
            "medium",
            "--cfg-scale",
            "1.4",
            "--cfg-max-tokens",
            "12",
            "--max-new-tokens",
            "48",
            "--no-eos",
            "--temperature",
            "0.0",
            "--dry-multiplier",
            "1.2",
            "--dry-base",
            "1.75",
            "--dry-allowed-length",
            "4",
            "--dry-penalty-last-n",
            "64",
            "--device",
            "cpu",
            *extra,
        )
        assert "dry=1.2@1.75^4/64" in dry_proc.stdout
        _assert_valid_midi(out_path)
    assert dry_cached_mid.read_bytes() == dry_uncached_mid.read_bytes()

    suite_spec_path = tmp_path / "dry_suite_spec.json"
    suite_spec_path.write_text(
        json.dumps(
            [
                {
                    "name": "chopin_medium_dry_test",
                    "style": "chopin",
                    "length": "medium",
                    "cfg_scale": 1.3,
                    "cfg_max_tokens": 8,
                    "seed": 7,
                }
            ]
        ),
        encoding="utf-8",
    )
    suite_out_dir = tmp_path / "dry_suite_out"
    _run_cli(
        "scripts/eval_suite.py",
        "--checkpoint",
        str(stage2_inf),
        "--output-dir",
        str(suite_out_dir),
        "--spec-json",
        str(suite_spec_path),
        "--max-new-tokens",
        "24",
        "--min-new-tokens",
        "8",
        "--dry-multiplier",
        "0.8",
        "--dry-base",
        "1.75",
        "--dry-allowed-length",
        "6",
        "--dry-penalty-last-n",
        "64",
    )
    suite_report = json.loads((suite_out_dir / "metrics_report.json").read_text(encoding="utf-8"))
    assert len(suite_report["files"]) == 1
    gen_entry = suite_report["files"][0]["generation"]
    assert gen_entry["min_new_tokens"] == 8
    assert gen_entry["dry_multiplier"] == 0.8
    assert gen_entry["dry_base"] == 1.75
    assert gen_entry["dry_allowed_length"] == 6
    assert gen_entry["dry_penalty_last_n"] == 64


def test_dry_anti_loop_breaks_pitch_jitter_loop_cli(tmp_path: Path) -> None:
    """Black-box CLI test proving dual-stream DRY breaks pitch loops with velocity/duration/
    timing jitter on v3 (vocab_size=262), while never penalizing EOS.
    """
    from nocturne.model import ModelConfig, PianoTransformer
    from nocturne.tokenizer import PianoTokenizer, TokenizerConfig

    tok_cfg = TokenizerConfig()
    tokenizer = PianoTokenizer(tok_cfg)
    assert tokenizer.vocab_size == 262
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        max_seq_len=128,
        dropout=0.0,
    )
    model = PianoTransformer(model_cfg)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        # Zeroed attention/FFN means ln_final(token_embedding(x)) @ token_embedding.T
        # scores tokens purely by dim-0 weight: NOTE_ON_60 > NOTE_ON_64 > NOTE_ON_67.
        model.ln_final.weight.fill_(1.0)
        model.token_embedding.weight[:, 0] = 0.25
        note60_id = tokenizer.name_to_token("NOTE_ON_60")
        note64_id = tokenizer.name_to_token("NOTE_ON_64")
        note67_id = tokenizer.name_to_token("NOTE_ON_67")
        model.token_embedding.weight[note60_id, 0] = 2.0
        model.token_embedding.weight[note64_id, 0] = 1.5
        model.token_embedding.weight[note67_id, 0] = 1.2

    ckpt_path = tmp_path / "looping_model.pt"
    torch.save(
        {
            "model_config": model_cfg.to_dict(),
            "tokenizer_config": tok_cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    # Prompt with 2 cycles of pitches (60, 64, 67, 72) where EVERY note has distinct
    # velocity/duration/onset-delta jitter so raw token matches are < 2, while pitch match is 4+.
    jitter_prompt = tmp_path / "pitch_jitter_prompt.mid"
    midi = mido.MidiFile(ticks_per_beat=500)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    for cycle in range(2):
        for step_idx, pitch in enumerate((60, 64, 67, 72)):
            vel = 36 + cycle * 28 + step_idx * 7
            gap = 30 + cycle * 40 + step_idx * 10
            dur = 90 + cycle * 70 + step_idx * 20
            track.append(mido.Message("note_on", note=pitch, velocity=vel, time=gap))
            track.append(mido.Message("note_off", note=pitch, velocity=0, time=dur))
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.save(str(jitter_prompt))

    no_dry_mid = tmp_path / "no_dry.mid"
    with_dry_mid = tmp_path / "with_dry.mid"
    with_dry_uncached_mid = tmp_path / "with_dry_uncached.mid"

    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--prompt-midi",
        str(jitter_prompt),
        "--output",
        str(no_dry_mid),
        "--max-new-tokens",
        "16",
        "--no-eos",
        "--temperature",
        "0.0",
        "--device",
        "cpu",
    )
    for out_path, extra in ((with_dry_mid, ()), (with_dry_uncached_mid, ("--no-cache",))):
        _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(ckpt_path),
            "--prompt-midi",
            str(jitter_prompt),
            "--output",
            str(out_path),
            "--max-new-tokens",
            "16",
            "--no-eos",
            "--temperature",
            "0.0",
            "--dry-multiplier",
            "5.0",
            "--dry-base",
            "1.75",
            "--dry-allowed-length",
            "4",
            "--dry-penalty-last-n",
            "128",
            "--device",
            "cpu",
            *extra,
        )

    assert with_dry_mid.read_bytes() == with_dry_uncached_mid.read_bytes()

    def _note_pitches(path: Path) -> list[int]:
        parsed = mido.MidiFile(str(path))
        return [msg.note for msg in parsed.tracks[0] if msg.type == "note_on" and msg.velocity > 0]

    no_dry_new_pitches = _note_pitches(no_dry_mid)[8:]
    with_dry_new_pitches = _note_pitches(with_dry_mid)[8:]
    # Without DRY, greedy decoding stays locked on pitch 60 for all 16 new notes.
    assert no_dry_new_pitches == [60] * 16
    # With DRY, pitch-stream DRY catches the jittered (60,64,67,72) repeat immediately on step 0
    # and breaks out of the pitch-60 loop into diverse pitches.
    assert with_dry_new_pitches[0] != 60
    assert len(set(with_dry_new_pitches)) >= 2

    # Verify EOS is never penalized even when DRY is strong: if EOS is ranked above fallback
    # notes, DRY penalizing the looping NOTE_ON_60 allows EOS to terminate cleanly.
    with torch.no_grad():
        model.token_embedding.weight[tokenizer.eos_id, 0] = 1.8
    eos_ckpt = tmp_path / "looping_model_eos.pt"
    torch.save(
        {
            "model_config": model_cfg.to_dict(),
            "tokenizer_config": tok_cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        eos_ckpt,
    )
    eos_out = tmp_path / "dry_eos.mid"
    eos_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(eos_ckpt),
        "--prompt-midi",
        str(jitter_prompt),
        "--output",
        str(eos_out),
        "--max-new-tokens",
        "16",
        "--temperature",
        "0.0",
        "--dry-multiplier",
        "5.0",
        "--dry-base",
        "1.75",
        "--dry-allowed-length",
        "4",
        "--device",
        "cpu",
    )
    assert "(EOS)" in eos_proc.stdout


def _write_rich_piano_midi(
    path: Path,
    *,
    pitches: list[int],
    step_ms: int = 220,
    duration_ms: int = 180,
    leading_silence_ms: int = 0,
    internal_gap_at: int | None = None,
    internal_gap_ms: int = 0,
) -> None:
    """Write a deterministic 1-tick-per-ms solo-piano MIDI with configurable timing/gaps."""
    midi = mido.MidiFile(ticks_per_beat=500)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))

    inter_gap_ms = max(0, step_ms - duration_ms)
    for idx, pitch in enumerate(pitches):
        if idx == 0:
            onset_delay = leading_silence_ms
        else:
            onset_delay = inter_gap_ms
            if internal_gap_at is not None and idx == internal_gap_at:
                onset_delay += internal_gap_ms
        track.append(mido.Message("note_on", note=pitch, velocity=82, time=onset_delay))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=duration_ms))

    track.append(mido.MetaMessage("end_of_track", time=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(path))


def _random_piano_pitches(
    seed: int,
    count: int,
    low: int = 48,
    high: int = 79,
) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(low, high) for _ in range(count)]


def test_multi_corpus_prepare_dedup_filter_and_progressive_train_e2e(tmp_path: Path) -> None:
    """Black-box CLI test for scripts/prepare_corpus.py + progressive-context train/generate:
    - Synthetic MAESTRO + ATEPP + Aria-MIDI ingestion (v3 vocab_size=262, zero-padded Aria stems,
      Top-80 composer transliteration, unmapped -> STYLE_UNCOND, --max-aria-uncond cap, ATEPP
      quality/missing-file/per-composition cap, Aria genre/score filter)
    - Default quality filters (short notes, short duration, few pitches, silence gap, corrupt MIDI)
    - Leak-free MAESTRO val/test dedup (all 5 paths: exact+offset, near timing, near score,
      canonical title, train duplicate, while preserving sibling opus works and untouched val/test)
    - corpus_report.json conservation and named_composer_share / uncond_style_share accounting
    - Progressive-context Stage 1 -> Stage 2 training (vocab_size=262, RoPE scaling, balanced
      piece & composer sampling) and conditioned generation.
    """
    # 1) Build synthetic MAESTRO v3.0.0 directory (2 train, 2 validation, 1 test).
    maestro_root = tmp_path / "maestro"
    maestro_dir = maestro_root / "maestro-v3.0.0"
    maestro_dir.mkdir(parents=True)

    maestro_train1_pitches = _random_piano_pitches(101, 160)
    maestro_train2_pitches = _random_piano_pitches(102, 160)
    maestro_val1_pitches = _random_piano_pitches(201, 160)
    maestro_val2_pitches = _random_piano_pitches(202, 160)
    maestro_test1_pitches = _random_piano_pitches(301, 160)

    maestro_rows = [
        (
            "Frédéric Chopin",
            "Ballade No. 1 in G Minor, Op. 23",
            "train",
            2018,
            "2018/train_chopin.midi",
            maestro_train1_pitches,
        ),
        (
            "Franz Liszt",
            "Liebestraum No. 3, S. 541",
            "train",
            2018,
            "2018/train_liszt.midi",
            maestro_train2_pitches,
        ),
        (
            "Frédéric Chopin",
            "Nocturne in D-flat Major, Op. 27, No. 2",
            "validation",
            2016,
            "2016/val_chopin_op27_2.midi",
            maestro_val1_pitches,
        ),
        (
            "Claude Debussy",
            "Clair de Lune",
            "validation",
            2016,
            "2016/val_debussy.midi",
            maestro_val2_pitches,
        ),
        (
            "Maurice Ravel",
            "Jeux d'eau",
            "test",
            2015,
            "2015/test_ravel.midi",
            maestro_test1_pitches,
        ),
    ]
    with (maestro_dir / "maestro-v3.0.0.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "canonical_composer",
                "canonical_title",
                "split",
                "year",
                "midi_filename",
                "audio_filename",
                "duration",
            ]
        )
        for composer, title, split, year, rel_midi, pitches in maestro_rows:
            _write_rich_piano_midi(maestro_dir / rel_midi, pitches=pitches)
            writer.writerow(
                [composer, title, split, year, rel_midi, rel_midi.replace(".midi", ".wav"), 35.2]
            )

    # 2) Build synthetic ATEPP v1.2 directory covering transliteration, per-composition cap,
    #    quality/missing-file filters, corrupt/degenerate MIDIs, and val/test dedup paths.
    atepp_root = tmp_path / "atepp"
    atepp_midi_root = atepp_root / "ATEPP-1.2"
    atepp_midi_root.mkdir(parents=True)

    atepp_specs = [
        # Accepted: composer transliteration -> COMPOSER_RACHMANINOFF
        (
            "perf_rach_1",
            "comp_rach_1",
            "Sergei Rachmaninow",
            "Prelude Op. 23 No. 5",
            "artist_r1",
            "high quality",
            "Rachmaninow/Prelude_Op23_No5/001.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(401, 160)),
        ),
        # Per-composition cap group (--atepp-max-per-composition 2):
        # keeps artist_b1 (hq) + artist_b2 (hq); drops second artist_b1 and empty-quality artist_b3.
        (
            "perf_beet_1",
            "comp_beet_cap",
            "Ludwig van Beethoven",
            "Sonata Op. 13",
            "artist_b1",
            "high quality",
            "Beethoven/Sonata_Op13/001.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(402, 160)),
        ),
        (
            "perf_beet_2",
            "comp_beet_cap",
            "Ludwig van Beethoven",
            "Sonata Op. 13",
            "artist_b1",
            "high quality",
            "Beethoven/Sonata_Op13/002.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(403, 160)),
        ),
        (
            "perf_beet_3",
            "comp_beet_cap",
            "Ludwig van Beethoven",
            "Sonata Op. 13",
            "artist_b2",
            "high quality",
            "Beethoven/Sonata_Op13/003.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(404, 160)),
        ),
        (
            "perf_beet_4",
            "comp_beet_cap",
            "Ludwig van Beethoven",
            "Sonata Op. 13",
            "artist_b3",
            "",
            "Beethoven/Sonata_Op13/004.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(405, 160)),
        ),
        # Dropped by metadata quality filter
        (
            "perf_low_q",
            "comp_low_q",
            "Wolfgang Amadeus Mozart",
            "Sonata K. 331",
            "artist_m1",
            "low quality",
            "Mozart/Sonata_K331/001.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(406, 160)),
        ),
        # Dropped as missing file on disk
        (
            "perf_missing",
            "comp_missing",
            "Johann Sebastian Bach",
            "Prelude BWV 846",
            "artist_j1",
            "high quality",
            "Bach/BWV846/does_not_exist.mid",
            None,
        ),
        # Dropped by canonical title dedup against MAESTRO validation Chopin Op. 27 No. 2
        (
            "perf_title_dup",
            "comp_chopin_27_2",
            "Fryderyk Szopen",
            "Nocturne Op. 27, No. 2",
            "artist_c1",
            "high quality",
            "Chopin/Nocturne_Op27_No2/001.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(407, 160)),
        ),
        # Accepted: sibling opus (Op. 27 No. 1) must NOT be blocked by Op. 27 No. 2
        (
            "perf_sibling_ok",
            "comp_chopin_27_1",
            "Fryderyk Szopen",
            "Nocturne Op. 27, No. 1",
            "artist_c2",
            "high quality",
            "Chopin/Nocturne_Op27_No1/001.mid",
            lambda p: _write_rich_piano_midi(p, pitches=_random_piano_pitches(408, 160)),
        ),
        # Dropped by exact content dedup (val_2 pitches + 2.0s leading silence offset)
        (
            "perf_exact_dup",
            "comp_exact_dup",
            "Johannes Brahms",
            "Intermezzo Op. 117 No. 1",
            "artist_br1",
            "high quality",
            "Brahms/Intermezzo/001.mid",
            lambda p: _write_rich_piano_midi(
                p, pitches=maestro_val2_pitches, leading_silence_ms=2000
            ),
        ),
        # Dropped by near timing shingle dedup (test_1 pitches + 4 extra tail notes)
        (
            "perf_timing_dup",
            "comp_timing_dup",
            "Robert Schumann",
            "Kinderszenen Op. 15",
            "artist_sc1",
            "high quality",
            "Schumann/Kinderszenen/001.mid",
            lambda p: _write_rich_piano_midi(
                p, pitches=[*maestro_test1_pitches, 60, 62, 64, 67]
            ),
        ),
        # Dropped by corrupt MIDI parse error
        (
            "perf_corrupt",
            "comp_corrupt",
            "Franz Schubert",
            "Impromptu D. 899",
            "artist_sb1",
            "high quality",
            "Schubert/Impromptu/corrupt.mid",
            lambda p: (p.parent.mkdir(parents=True, exist_ok=True), p.write_bytes(b"BAD_MIDI")),
        ),
        # Dropped by quality_min_notes (< 80 notes)
        (
            "perf_short_notes",
            "comp_short_notes",
            "Franz Schubert",
            "Short Fragment D. 915",
            "artist_sb2",
            "high quality",
            "Schubert/Short/001.mid",
            lambda p: _write_rich_piano_midi(
                p, pitches=_random_piano_pitches(409, 15), step_ms=2500, duration_ms=2000
            ),
        ),
        # Dropped by quality_silence_gap (> 12s internal silence gap)
        (
            "perf_silent_gap",
            "comp_silent_gap",
            "Joseph Haydn",
            "Sonata Hob. XVI:50",
            "artist_h1",
            "high quality",
            "Haydn/Sonata/001.mid",
            lambda p: _write_rich_piano_midi(
                p,
                pitches=_random_piano_pitches(410, 120),
                step_ms=300,
                duration_ms=240,
                internal_gap_at=60,
                internal_gap_ms=15_000,
            ),
        ),
    ]
    with (atepp_root / "ATEPP-metadata-1.2.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "perf_id",
                "composition_id",
                "composer",
                "track",
                "artist_id",
                "quality",
                "midi_path",
                "track_duration",
            ]
        )
        for perf_id, comp_id, composer, track, artist_id, quality, rel_midi, writer_fn in (
            atepp_specs
        ):
            if writer_fn is not None:
                writer_fn(atepp_midi_root / rel_midi)
            writer.writerow([perf_id, comp_id, composer, track, artist_id, quality, rel_midi, 35.2])

    # 3) Build synthetic Aria-MIDI v1 unique directory with zero-padded 6-digit stems
    #    mapping to unpadded metadata.json keys + genre/audio_score/quality/dedup/uncond-cap cases.
    aria_root = tmp_path / "aria"
    aria_nested = aria_root / "aria-midi-v1-unique-ext"
    aria_data_dir = aria_nested / "data" / "aa"
    aria_data_dir.mkdir(parents=True)

    aria_metadata = {
        "31484": {
            "metadata": {
                "composer": "rakhmaninov",
                "genre": "classical",
                "form": "prelude",
                "opus": "32",
                "piece_number": "5",
                "performer": "aria_p1",
            },
            "audio_scores": {"0": 0.96},
        },
        "42": {
            "metadata": {
                "composer": "unknown_composer",
                "genre": "classical",
                "form": "etude",
                "performer": "aria_p2",
            },
            "audio_scores": {"1": 0.95},
        },
        "43": {
            "metadata": {
                "composer": "unmapped_pianist",
                "genre": "classical",
                "form": "nocturne",
                "performer": "aria_p3",
            },
            "audio_scores": {"0": 0.91},
        },
        "100": {
            "metadata": {"composer": "mozart", "genre": "jazz"},
            "audio_scores": {"0": 0.98},
        },
        "101": {
            "metadata": {"composer": "bach", "genre": "classical"},
            "audio_scores": {"0": 0.72},
        },
        "102": {
            "metadata": {"composer": "grieg", "genre": "classical"},
            "audio_scores": {"0": 0.95},
        },
        "103": {
            "metadata": {"composer": "scarlatti", "genre": "classical"},
            "audio_scores": {"0": 0.97},
        },
        "104": {
            "metadata": {"composer": "schumann", "genre": "classical"},
            "audio_scores": {"0": 0.95},
        },
        "105": {
            "metadata": {"composer": "brahms", "genre": "classical"},
            "audio_scores": {"0": 0.95},
        },
    }
    (aria_nested / "metadata.json").write_text(
        json.dumps(aria_metadata, indent=2), encoding="utf-8"
    )

    # Accepted: zero-padded stem 031484_0 -> key "31484", rakhmaninov -> COMPOSER_RACHMANINOFF
    _write_rich_piano_midi(
        aria_data_dir / "031484_0.mid", pitches=_random_piano_pitches(501, 160)
    )
    # Accepted (higher audio_score 0.95): stem 000042_1 -> STYLE_UNCOND
    _write_rich_piano_midi(
        aria_data_dir / "000042_1.mid", pitches=_random_piano_pitches(502, 160)
    )
    # Dropped by --max-aria-uncond 1 (lower audio_score 0.91): stem 000043_0 -> STYLE_UNCOND
    _write_rich_piano_midi(
        aria_data_dir / "000043_0.mid", pitches=_random_piano_pitches(506, 160)
    )
    # Dropped: non-classical genre
    _write_rich_piano_midi(
        aria_data_dir / "000100_0.mid", pitches=_random_piano_pitches(503, 160)
    )
    # Dropped: low audio_score (0.72 < 0.90)
    _write_rich_piano_midi(
        aria_data_dir / "000101_0.mid", pitches=_random_piano_pitches(504, 160)
    )
    # Dropped: near score pitch-shingle dedup against val_2 (1.6x tempo stretch defeats timing)
    _write_rich_piano_midi(
        aria_data_dir / "000102_0.mid",
        pitches=maestro_val2_pitches,
        step_ms=352,
        duration_ms=280,
    )
    # Dropped: train-vs-train exact duplicate of maestro_train_1
    _write_rich_piano_midi(aria_data_dir / "000103_0.mid", pitches=maestro_train1_pitches)
    # Dropped: quality_min_duration (90 notes packed into ~10.8s < 30.0s)
    _write_rich_piano_midi(
        aria_data_dir / "000104_0.mid",
        pitches=_random_piano_pitches(505, 90),
        step_ms=120,
        duration_ms=100,
    )
    # Dropped: quality_min_unique_pitches (only 4 unique pitches < 12)
    _write_rich_piano_midi(
        aria_data_dir / "000105_0.mid",
        pitches=[60, 62, 64, 67] * 25,
        step_ms=340,
        duration_ms=260,
    )

    # 4) Run scripts/prepare_corpus.py end-to-end with default quality thresholds, strict dedup,
    #    and --max-aria-uncond 1.
    token_dir = tmp_path / "tokens_multi"
    prep_proc = _run_cli(
        "scripts/prepare_corpus.py",
        "--maestro-dir",
        str(maestro_root),
        "--atepp-dir",
        str(atepp_root),
        "--aria-dir",
        str(aria_root),
        "--output-dir",
        str(token_dir),
        "--atepp-max-per-composition",
        "2",
        "--max-aria-uncond",
        "1",
        "--workers",
        "2",
        "--chunksize",
        "4",
    )
    assert "Multi-Corpus Summary" in prep_proc.stdout

    # Verify standard v3 uint16 shard layout and 262-token Top-80 + LENGTH_* tokenizer metadata.
    for split in ("train", "validation", "test"):
        assert (token_dir / f"{split}.tokens.npy").is_file()
        assert (token_dir / f"{split}.offsets.npy").is_file()
        assert (token_dir / f"{split}.styles.npy").is_file()

    meta = json.loads((token_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["format_version"] == "v3"
    assert meta["vocab_size"] == 262
    assert meta["tokenizer_config"]["version"] == "v3"
    assert meta["tokenizer_config"]["include_length_tokens"] is True

    # Verify untouched MAESTRO validation/test benchmarks and merged train count/styles.
    assert meta["splits"]["validation"]["num_sequences"] == 2
    assert meta["splits"]["test"]["num_sequences"] == 1
    assert meta["splits"]["train"]["num_sequences"] == 8
    assert meta["splits"]["train"]["style_counts"] == {
        "COMPOSER_CHOPIN": 2,
        "COMPOSER_LISZT": 1,
        "COMPOSER_BEETHOVEN": 2,
        "COMPOSER_RACHMANINOFF": 2,
        "STYLE_UNCOND": 1,
    }

    # Verify corpus_report.json conservation, source stats, named/uncond shares, quality drops,
    # --max-aria-uncond cap, and all 5 dedup paths.
    report_path = token_dir / "corpus_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["tokenizer"]["version"] == "v3"
    assert report["tokenizer"]["vocab_size"] == 262

    train_report = report["splits"]["train"]
    by_source = train_report["by_source"]
    assert by_source["maestro"]["scanned"] == 2
    assert by_source["maestro"]["accepted"] == 2
    assert by_source["maestro"]["dropped"] == 0
    assert by_source["atepp"]["scanned"] == 14
    assert by_source["atepp"]["accepted"] == 4
    assert by_source["atepp"]["dropped"] == 10
    assert by_source["aria"]["scanned"] == 9
    assert by_source["aria"]["accepted"] == 2
    assert by_source["aria"]["dropped"] == 7
    for src_stats in by_source.values():
        assert src_stats["scanned"] == src_stats["accepted"] + src_stats["dropped"]

    named_share = train_report["named_composer_share"]
    uncond_share = train_report["uncond_style_share"]
    assert named_share["count"] == 7
    assert named_share["ratio"] == round(7 / 8, 4)
    assert uncond_share["count"] == 1
    assert uncond_share["ratio"] == round(1 / 8, 4)
    assert named_share["count"] + uncond_share["count"] == train_report["num_sequences"]
    assert named_share["tokens"] + uncond_share["tokens"] == train_report["total_tokens"]

    drop_reasons = report["drop_reasons"]
    assert drop_reasons["atepp_composition_cap"] == 2
    assert drop_reasons["atepp_quality:low_quality"] == 1
    assert drop_reasons["atepp_missing_file"] == 1
    assert drop_reasons["aria_non_classical"] == 1
    assert drop_reasons["aria_low_audio_score"] == 1
    assert drop_reasons["cap_aria_uncond"] == 1
    assert drop_reasons["midi_parse_error"] == 1
    assert drop_reasons["quality_min_notes"] == 1
    assert drop_reasons["quality_min_duration"] == 1
    assert drop_reasons["quality_min_unique_pitches"] == 1
    assert drop_reasons["quality_silence_gap"] == 1

    dedup = report["dedup_summary"]
    assert dedup["mode"] == "strict"
    assert dedup["ref_val_test_count"] == 3
    assert dedup["exact_content_drops"] == 1
    assert dedup["near_timing_drops"] == 1
    assert dedup["near_score_drops"] == 1
    assert dedup["canonical_title_drops"] == 1
    assert dedup["train_duplicate_drops"] == 1
    assert len(dedup["sample_matches"]) == 4

    # 5) Progressive-context training compatibility on tokens_multi shards:
    #    Stage 1 (ctx=64, theta=50k, vocab=262 LENGTH_*, balanced piece & composer sampling)
    #    -> Stage 2 (ctx=128, theta=300k RoPE extension) -> conditioned generation.
    stage1_dir = tmp_path / "ckpt_multi_stage1"
    stage1_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(stage1_dir),
        "--preset",
        "small",
        "--d-model",
        "64",
        "--n-heads",
        "4",
        "--n-layers",
        "2",
        "--d-ff",
        "128",
        "--context-length",
        "64",
        "--rope-theta",
        "50000",
        "--length-dropout-prob",
        "0.15",
        "--piece-sampling",
        "balanced",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--bos-sample-prob",
        "0.15",
        "--eos-sample-prob",
        "0.15",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "sampling=balanced" in stage1_proc.stdout
    assert "composer_sampling=balanced(max_uncond=0.25)" in stage1_proc.stdout
    assert "final_step=2" in stage1_proc.stdout
    stage1_inf = stage1_dir / "best_inference.pt"
    assert stage1_inf.is_file()
    s1_payload = torch.load(stage1_inf, map_location="cpu", weights_only=False)
    assert s1_payload["model_config"]["vocab_size"] == 262
    assert s1_payload["model_config"]["max_seq_len"] == 64
    assert s1_payload["model_config"]["rope_theta"] == 50000.0
    assert s1_payload["tokenizer_config"]["include_length_tokens"] is True

    stage2_dir = tmp_path / "ckpt_multi_stage2"
    stage2_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(stage2_dir),
        "--init-from",
        str(stage1_inf),
        "--context-length",
        "128",
        "--rope-theta",
        "300000",
        "--piece-sampling",
        "balanced",
        "--composer-sampling",
        "balanced",
        "--max-uncond-style-share",
        "0.25",
        "--random-crop",
        "--bos-sample-prob",
        "0.15",
        "--eos-sample-prob",
        "0.15",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "max_seq_len=64->128" in stage2_proc.stdout
    assert "rope_theta=50000->300000" in stage2_proc.stdout
    assert "sampling=balanced" in stage2_proc.stdout
    assert "composer_sampling=balanced(max_uncond=0.25)" in stage2_proc.stdout
    assert "final_step=2" in stage2_proc.stdout
    stage2_inf = stage2_dir / "best_inference.pt"
    assert stage2_inf.is_file()
    s2_payload = torch.load(stage2_inf, map_location="cpu", weights_only=False)
    assert s2_payload["model_config"]["vocab_size"] == 262
    assert s2_payload["model_config"]["max_seq_len"] == 128
    assert s2_payload["model_config"]["rope_theta"] == 300000.0

    # Verify generation works cleanly from the multi-corpus progressive-context checkpoint.
    gen_mid = tmp_path / "multi_corpus_rachmaninoff.mid"
    gen_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(stage2_inf),
        "--output",
        str(gen_mid),
        "--style",
        "rachmaninoff",
        "--length",
        "short",
        "--cfg-scale",
        "1.4",
        "--max-new-tokens",
        "24",
        "--no-eos",
        "--seed",
        "13",
        "--device",
        "cpu",
    )
    assert "style=COMPOSER_RACHMANINOFF" in gen_proc.stdout
    assert "length=LENGTH_SHORT" in gen_proc.stdout
    _assert_valid_midi(gen_mid)


def test_multi_style_blending_and_morphing_cli(tmp_path: Path) -> None:
    """Black-box CLI test guarding multi-composer blending (PoE/MoE), preset & custom
    second-based style morphing curves, KV-cache parity, CFG interoperability, and
    strict validation (non-negative weights, valid composers, increasing timestamps).
    """
    from nocturne.model import ModelConfig, PianoTransformer
    from nocturne.tokenizer import PianoTokenizer, TokenizerConfig

    torch.manual_seed(7)
    tok_cfg = TokenizerConfig()
    tokenizer = PianoTokenizer(tok_cfg)
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=32,
        n_heads=2,
        n_layers=2,
        d_ff=64,
        max_seq_len=32,
        dropout=0.0,
    )
    model = PianoTransformer(model_cfg)
    ckpt_path = tmp_path / "tiny_multi_style.pt"
    torch.save(
        {
            "model_config": model_cfg.to_dict(),
            "tokenizer_config": tok_cfg.to_dict(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    # 1) Static 2-style PoE: cached vs --no-cache must match bit-for-bit across sliding window.
    poe_cached = tmp_path / "poe_cached.mid"
    poe_uncached = tmp_path / "poe_uncached.mid"
    poe_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(poe_cached),
        "--style",
        "ravel:0.5,chopin:0.5",
        "--style-blend",
        "poe",
        "--length",
        "medium",
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--temperature",
        "0.95",
        "--top-p",
        "0.95",
        "--seed",
        "101",
        "--device",
        "cpu",
    )
    assert "style=poe[RAVEL:0.50,CHOPIN:0.50]" in poe_proc.stdout
    _assert_valid_midi(poe_cached)

    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(poe_uncached),
        "--style",
        "ravel:0.5,chopin:0.5",
        "--style-blend",
        "poe",
        "--length",
        "medium",
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--no-cache",
        "--temperature",
        "0.95",
        "--top-p",
        "0.95",
        "--seed",
        "101",
        "--device",
        "cpu",
    )
    assert poe_cached.read_bytes() == poe_uncached.read_bytes()

    # 2) Static 3-style MoE with num_samples=2 and equal default weights.
    moe_dir = tmp_path / "moe_samples"
    moe_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(moe_dir),
        "--style",
        "ravel,chopin,debussy",
        "--style-blend",
        "moe",
        "--num-samples",
        "2",
        "--max-new-tokens",
        "24",
        "--no-eos",
        "--seed",
        "7",
        "--device",
        "cpu",
    )
    assert "style=moe[RAVEL:0.33,CHOPIN:0.33,DEBUSSY:0.33]" in moe_proc.stdout
    for idx in range(2):
        _assert_valid_midi(moe_dir / f"sample_{idx:03d}.mid")

    # 3) Preset arch + cycle curves with CFG decay past max_seq_len.
    arch_mid = tmp_path / "arch_morph.mid"
    arch_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(arch_mid),
        "--style",
        "chopin,debussy",
        "--style-curve",
        "arch:120s",
        "--cfg-scale",
        "1.3",
        "--cfg-max-tokens",
        "10",
        "--max-new-tokens",
        "38",
        "--no-eos",
        "--seed",
        "42",
        "--device",
        "cpu",
    )
    assert (
        "style=poe/cosine[0s=CHOPIN:0.90+DEBUSSY:0.10 -> 60s=CHOPIN:0.10+DEBUSSY:0.90"
        in arch_proc.stdout
    )
    _assert_valid_midi(arch_mid)

    cycle_mid = tmp_path / "cycle_morph.mid"
    cycle_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(cycle_mid),
        "--style",
        "chopin,debussy,ravel",
        "--style-curve",
        "cycle:90s:linear",
        "--max-new-tokens",
        "24",
        "--no-eos",
        "--seed",
        "11",
        "--device",
        "cpu",
    )
    assert "style=poe/linear[" in cycle_proc.stdout
    assert "30s=CHOPIN:0.05+DEBUSSY:0.90+RAVEL:0.05" in cycle_proc.stdout
    _assert_valid_midi(cycle_mid)

    # 4) Custom second-based keyframe curve with step interpolation.
    custom_mid = tmp_path / "custom_keyframes.mid"
    custom_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(custom_mid),
        "--style",
        "0s=chopin:0.9,debussy:0.1; 10s=debussy:0.8,ravel:0.2; 20s=chopin:1",
        "--style-curve",
        "step",
        "--max-new-tokens",
        "24",
        "--no-eos",
        "--seed",
        "19",
        "--device",
        "cpu",
    )
    assert "style=poe/step[" in custom_proc.stdout
    _assert_valid_midi(custom_mid)

    # 5) Strict input validation: negative weights, unknown composer, bad timestamps, bad preset.
    invalid_cases = (
        ("--style", "ravel:1.2,czerny:-0.2"),
        ("--style", "chopin:0.5,notarealcomposer:0.5"),
        ("--style", "10s=chopin:1; 5s=debussy:1"),
        ("--style", "chopin", "--style-curve", "arch:60s"),
    )
    for extra_args in invalid_cases:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/generate.py"),
                "--checkpoint",
                str(ckpt_path),
                "--output",
                str(tmp_path / "bad.mid"),
                "--max-new-tokens",
                "8",
                "--device",
                "cpu",
                *extra_args,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure for {extra_args}, got rc=0"


def test_silence_and_pedal_guards_cli(tmp_path: Path) -> None:
    """Black-box CLI test for --max-silence-sec and --max-silent-pedals guards."""
    from nocturne.metrics import analyze_midi_file
    from nocturne.model import ModelConfig, PianoTransformer
    from nocturne.tokenizer import PianoTokenizer, TokenizerConfig

    tokenizer = PianoTokenizer(TokenizerConfig(include_length_tokens=True))
    torch.manual_seed(13)
    model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        dropout=0.0,
    )
    model = PianoTransformer(model_cfg)
    # Build a deterministic biased checkpoint whose tied lm_head strictly ranks
    # TIME_SHIFT_2000ms > TIME_SHIFT_1000ms > PEDAL_ON > PEDAL_OFF > EOS > VEL > NOTE_ON > DUR.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "weight" in name and ("norm" in name or "ln" in name):
                param.fill_(1.0)
            else:
                param.zero_()
        model.token_embedding.weight[:, 0] = 1.0
        ts_2000 = tokenizer.name_to_token("TIME_SHIFT_2000ms")
        ts_1000 = tokenizer.name_to_token("TIME_SHIFT_1000ms")
        model.token_embedding.weight[ts_2000, 0] = 8.0
        model.token_embedding.weight[ts_1000, 0] = 7.5
        model.token_embedding.weight[tokenizer.pedal_on_id, 0] = 7.0
        model.token_embedding.weight[tokenizer.pedal_off_id, 0] = 6.5
        model.token_embedding.weight[tokenizer.eos_id, 0] = 5.0
        model.token_embedding.weight[tokenizer.velocity_offset + 8, 0] = 4.0
        model.token_embedding.weight[tokenizer.note_on_offset + 39, 0] = 3.5
        model.token_embedding.weight[tokenizer.duration_offset + 15, 0] = 3.0

    ckpt_path = tmp_path / "pedal_protester_ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "tokenizer_config": tokenizer.config.to_dict(),
        },
        ckpt_path,
    )

    # 1) Without guards + --no-eos: greedy decoding stalls in pure TIME_SHIFT_2000ms silence.
    unguarded_mid = tmp_path / "unguarded.mid"
    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(unguarded_mid),
        "--max-new-tokens",
        "20",
        "--no-eos",
        "--temperature",
        "0.0",
        "--device",
        "cpu",
    )
    unguarded_metrics = analyze_midi_file(unguarded_mid)
    assert unguarded_metrics.note_count == 0
    assert unguarded_metrics.duration_sec >= 30.0

    # 2) With --max-silence-sec 2.0 --max-silent-pedals 1 --no-eos:
    #    forced to emit notes, silence strictly <= 2.0s, and cached == --no-cache.
    guarded_cached = tmp_path / "guarded_cached.mid"
    guarded_uncached = tmp_path / "guarded_uncached.mid"
    common_guard_args = (
        "--checkpoint",
        str(ckpt_path),
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--temperature",
        "0.0",
        "--max-silence-sec",
        "2.0",
        "--max-silent-pedals",
        "1",
        "--device",
        "cpu",
    )
    guard_proc = _run_cli(
        "scripts/generate.py",
        "--output",
        str(guarded_cached),
        *common_guard_args,
    )
    assert "max_silence=2s" in guard_proc.stdout
    assert "max_silent_pedals=1" in guard_proc.stdout
    _run_cli(
        "scripts/generate.py",
        "--output",
        str(guarded_uncached),
        "--no-cache",
        *common_guard_args,
    )
    assert guarded_cached.read_bytes() == guarded_uncached.read_bytes()

    guarded_metrics = analyze_midi_file(guarded_cached)
    assert guarded_metrics.note_count >= 5
    assert guarded_metrics.max_consecutive_silence_sec <= 2.05

    # Verify MIDI never emits >1 sustain pedal event between notes or consecutive duplicates.
    mid = mido.MidiFile(guarded_cached)
    silent_pedals = 0
    last_pedal_on: bool | None = None
    for msg in mid:
        if msg.type == "note_on" and msg.velocity > 0:
            silent_pedals = 0
        elif msg.type == "control_change" and msg.control == 64:
            is_on = msg.value >= 64
            assert is_on != last_pedal_on, "Unexpected redundant consecutive pedal state"
            last_pedal_on = is_on
            silent_pedals += 1
            assert silent_pedals <= 1, f"Exceeded max_silent_pedals=1 ({silent_pedals})"

    # 3) With EOS allowed: silence guard lets model cleanly terminate via EOS instead of stalling.
    eos_mid = tmp_path / "guarded_eos.mid"
    eos_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(ckpt_path),
        "--output",
        str(eos_mid),
        "--max-new-tokens",
        "40",
        "--temperature",
        "0.0",
        "--max-silence-sec",
        "2.0",
        "--max-silent-pedals",
        "2",
        "--device",
        "cpu",
    )
    assert "(EOS)" in eos_proc.stdout
    eos_metrics = analyze_midi_file(eos_mid)
    assert eos_metrics.duration_sec <= 2.05

    # 4) Prompt continuation with a 4.0s ringing note: --max-silence-sec 1.0 must allow the note
    #    to ring its full 4.0s plus up to 1.0s true silence (total >= 4.5s, <= 5.05s) before EOS.
    prompt_mid = tmp_path / "long_note_prompt.mid"
    prompt_file = mido.MidiFile(ticks_per_beat=480)
    prompt_track = mido.MidiTrack()
    prompt_track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    prompt_track.append(mido.Message("note_on", note=60, velocity=64, time=0))
    prompt_track.append(mido.Message("note_off", note=60, velocity=0, time=3840))  # 4.0s
    prompt_file.tracks.append(prompt_track)
    prompt_file.save(prompt_mid)

    cont_cached = tmp_path / "cont_cached.mid"
    cont_uncached = tmp_path / "cont_uncached.mid"
    cont_args = (
        "--checkpoint",
        str(ckpt_path),
        "--prompt-midi",
        str(prompt_mid),
        "--max-new-tokens",
        "30",
        "--temperature",
        "0.0",
        "--max-silence-sec",
        "1.0",
        "--max-silent-pedals",
        "2",
        "--device",
        "cpu",
    )
    cont_proc = _run_cli("scripts/generate.py", "--output", str(cont_cached), *cont_args)
    assert "(EOS)" in cont_proc.stdout
    _run_cli("scripts/generate.py", "--output", str(cont_uncached), "--no-cache", *cont_args)
    assert cont_cached.read_bytes() == cont_uncached.read_bytes()
    cont_metrics = analyze_midi_file(cont_cached)
    assert 4.5 <= cont_metrics.duration_sec <= 5.05

    # 5) Invalid CLI arguments rejected cleanly.
    for bad_args in (
        ("--max-silence-sec", "0"),
        ("--max-silence-sec", "-2.5"),
        ("--max-silent-pedals", "-1"),
    ):
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts/generate.py"),
                "--checkpoint",
                str(ckpt_path),
                "--output",
                str(tmp_path / "bad_guard.mid"),
                "--max-new-tokens",
                "8",
                "--device",
                "cpu",
                *bad_args,
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected failure for {bad_args}, got rc=0"


def test_stage5_profile_tokens_warm_start_generate_evaluate_e2e(tmp_path: Path) -> None:
    """Black-box CPU E2E test for Stage 5 musical profile tokens (vocab_size 262 -> 288):
    - On-disk v3 uint16 shards stay 262-vocab (include_profile_tokens=False)
    - 262-vocab base train -> 262 -> 288 --init-from warm-start (--use-profile-tokens)
    - 288-vocab --auto-resume
    - Profile-conditioned scripts/generate.py (default UNSPEC, all 6 explicit flags + CFG +
      sliding window + KV-cache parity, --style uncond + profile CFG decay, prompt-MIDI
      continuation, and negative guard on 262-vocab checkpoint)
    - scripts/evaluate_midi.py on generated batch + scripts/remote_run.py launch --dry-run.
    """
    maestro_root = _create_mini_maestro(tmp_path / "maestro")
    token_dir = tmp_path / "tokens_v3"
    _run_cli(
        "scripts/tokenize_maestro.py",
        "--data-dir",
        str(maestro_root),
        "--output-dir",
        str(token_dir),
    )
    meta = json.loads((token_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["vocab_size"] == 262
    assert meta["tokenizer_config"]["include_length_tokens"] is True
    assert meta["tokenizer_config"]["include_profile_tokens"] is False

    # 1) Train a compact 262-vocab base checkpoint on CPU.
    base_dir = tmp_path / "ckpt_base_262"
    base_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(base_dir),
        "--preset",
        "small",
        "--d-model",
        "64",
        "--n-heads",
        "4",
        "--n-layers",
        "2",
        "--d-ff",
        "128",
        "--context-length",
        "32",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "2",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "final_step=2" in base_proc.stdout
    base_inf = base_dir / "best_inference.pt"
    assert base_inf.is_file()
    base_payload = torch.load(base_inf, map_location="cpu", weights_only=False)
    assert base_payload["model_config"]["vocab_size"] == 262
    assert base_payload["tokenizer_config"]["include_length_tokens"] is True
    assert base_payload["tokenizer_config"]["include_profile_tokens"] is False

    # Guard: --use-profile-tokens cannot be combined with --no-length-tokens.
    bad_train_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/train.py"),
            "--token-dir",
            str(token_dir),
            "--output-dir",
            str(tmp_path / "bad_profile_train"),
            "--use-profile-tokens",
            "--no-length-tokens",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_train_proc.returncode != 0

    # 2) Warm-start 262 -> 288 with online post-augmentation profile labeling.
    profile_dir = tmp_path / "ckpt_stage5_288"
    profile_train_common = [
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(profile_dir),
        "--context-length",
        "32",
        "--use-profile-tokens",
        "--profile-dropout-prob",
        "0.25",
        "--all-profile-dropout-prob",
        "0.10",
        "--style-dropout-prob",
        "0.15",
        "--length-dropout-prob",
        "0.15",
        "--time-stretch-range",
        "0.05",
        "--random-crop",
        "--bos-sample-prob",
        "0.15",
        "--eos-sample-prob",
        "0.15",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "2",
        "--eval-max-batches",
        "2",
        "--save-interval",
        "2",
        "--log-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    ]
    warm_proc = _run_cli(
        "scripts/train.py",
        *profile_train_common,
        "--init-from",
        str(base_inf),
        "--max-steps",
        "2",
    )
    assert "Warm-starting weights" in warm_proc.stdout
    assert "vocab_ext=262->288" in warm_proc.stdout
    assert "profile_drop=0.25(all=0.10)" in warm_proc.stdout
    assert "steps=0->2" in warm_proc.stdout
    assert "final_step=2" in warm_proc.stdout
    assert (profile_dir / "latest.pt").is_file()
    assert (profile_dir / "best.pt").is_file()
    assert (profile_dir / "metrics.jsonl").is_file()
    profile_inf = profile_dir / "best_inference.pt"
    assert profile_inf.is_file()

    warm_payload = torch.load(profile_inf, map_location="cpu", weights_only=False)
    assert warm_payload["model_config"]["vocab_size"] == 288
    assert warm_payload["tokenizer_config"]["include_length_tokens"] is True
    assert warm_payload["tokenizer_config"]["include_profile_tokens"] is True

    # 3) Auto-resume the 288-vocab run from latest.pt (step 2 -> 4).
    resume_proc = _run_cli(
        "scripts/train.py",
        *profile_train_common,
        "--auto-resume",
        "--max-steps",
        "4",
    )
    assert "Auto-resuming from existing checkpoint" in resume_proc.stdout
    assert "profile_drop=0.25(all=0.10)" in resume_proc.stdout
    assert "steps=2->4" in resume_proc.stdout
    assert "final_step=4" in resume_proc.stdout

    resumed_payload = torch.load(profile_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert resumed_payload["step"] == 4
    assert resumed_payload["model_config"]["vocab_size"] == 288
    assert resumed_payload["tokenizer_config"]["include_profile_tokens"] is True

    # 4) Profile-conditioned CLI generation on the 288-vocab checkpoint.
    gen_dir = tmp_path / "gen_288"
    gen_dir.mkdir(parents=True)

    # 4a) Default UNSPEC profile (no profile CLI flags passed).
    unspec_mid = gen_dir / "unspec_default.mid"
    unspec_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(profile_inf),
        "--output",
        str(unspec_mid),
        "--style",
        "chopin",
        "--length",
        "short",
        "--max-new-tokens",
        "16",
        "--no-eos",
        "--seed",
        "11",
        "--device",
        "cpu",
    )
    assert "style=COMPOSER_CHOPIN" in unspec_proc.stdout
    assert "length=LENGTH_SHORT" in unspec_proc.stdout
    assert "profile=unspec" in unspec_proc.stdout
    _assert_valid_midi(unspec_mid)

    # 4b) All 6 explicit profile flags + CFG + sliding window (40 > ctx=32) +
    #     greedy KV-cache vs --no-cache byte parity.
    explicit_cached = gen_dir / "explicit_all6_cfg.mid"
    explicit_uncached = tmp_path / "explicit_all6_cfg_uncached.mid"
    explicit_args = (
        "--checkpoint",
        str(profile_inf),
        "--style",
        "chopin",
        "--length",
        "short",
        "--pace",
        "fast",
        "--texture",
        "chordal",
        "--voicing",
        "cantabile",
        "--dynamics",
        "bold",
        "--harmony",
        "chromatic",
        "--energy",
        "arch",
        "--cfg-scale",
        "1.6",
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--temperature",
        "0.0",
        "--device",
        "cpu",
    )
    explicit_proc = _run_cli(
        "scripts/generate.py",
        "--output",
        str(explicit_cached),
        *explicit_args,
    )
    assert (
        "profile=PACE_FAST,TEXTURE_CHORDAL,VOICING_CANTABILE,"
        "DYNAMICS_BOLD,HARMONY_CHROMATIC,ENERGY_ARCH" in explicit_proc.stdout
    )
    assert "cfg_scale=1.6" in explicit_proc.stdout
    _run_cli(
        "scripts/generate.py",
        "--output",
        str(explicit_uncached),
        "--no-cache",
        *explicit_args,
    )
    assert explicit_cached.read_bytes() == explicit_uncached.read_bytes()
    _assert_valid_midi(explicit_cached)

    # 4c) --style uncond paired with partial profile flags + decaying CFG past max_seq_len +
    #     KV-cache vs --no-cache parity.
    uncond_prof_cached = gen_dir / "uncond_profile_cfg.mid"
    uncond_prof_uncached = tmp_path / "uncond_profile_cfg_uncached.mid"
    uncond_prof_args = (
        "--checkpoint",
        str(profile_inf),
        "--style",
        "uncond",
        "--pace",
        "slow",
        "--energy",
        "fade",
        "--cfg-scale",
        "1.5",
        "--cfg-max-tokens",
        "10",
        "--max-new-tokens",
        "40",
        "--no-eos",
        "--temperature",
        "0.0",
        "--device",
        "cpu",
    )
    uncond_prof_proc = _run_cli(
        "scripts/generate.py",
        "--output",
        str(uncond_prof_cached),
        *uncond_prof_args,
    )
    assert "style=STYLE_UNCOND" in uncond_prof_proc.stdout
    assert "profile=PACE_SLOW,ENERGY_FADE" in uncond_prof_proc.stdout
    assert "cfg_scale=1.5->1.0@10" in uncond_prof_proc.stdout
    _run_cli(
        "scripts/generate.py",
        "--output",
        str(uncond_prof_uncached),
        "--no-cache",
        *uncond_prof_args,
    )
    assert uncond_prof_cached.read_bytes() == uncond_prof_uncached.read_bytes()
    _assert_valid_midi(uncond_prof_cached)

    # 4d) Prompt-MIDI continuation on 288-vocab checkpoint with profile flags + CFG.
    motif_path = tmp_path / "motif_288.mid"
    _write_piano_midi(motif_path, (60, 64, 67, 72))
    cont_mid = gen_dir / "prompt_cont_profile.mid"
    cont_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(profile_inf),
        "--prompt-midi",
        str(motif_path),
        "--prompt-max-tokens",
        "8",
        "--style",
        "chopin",
        "--pace",
        "moderate",
        "--texture",
        "balanced",
        "--cfg-scale",
        "1.4",
        "--output",
        str(cont_mid),
        "--max-new-tokens",
        "16",
        "--no-eos",
        "--seed",
        "13",
        "--device",
        "cpu",
    )
    assert "profile=PACE_MODERATE,TEXTURE_BALANCED" in cont_proc.stdout
    _assert_valid_midi(cont_mid, require_notes=True)

    # 4e) Negative guard: passing any profile flag to a 262-vocab checkpoint must fail cleanly.
    bad_profile_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/generate.py"),
            "--checkpoint",
            str(base_inf),
            "--output",
            str(tmp_path / "bad_profile_262.mid"),
            "--pace",
            "fast",
            "--energy",
            "arch",
            "--max-new-tokens",
            "8",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_profile_proc.returncode != 0
    assert "does not include musical profile tokens" in bad_profile_proc.stderr
    assert "--pace" in bad_profile_proc.stderr

    # 5) Evaluate the generated 288-vocab MIDI batch with scripts/evaluate_midi.py.
    report_path = tmp_path / "stage5_metrics.json"
    eval_proc = _run_cli(
        "scripts/evaluate_midi.py",
        str(gen_dir),
        "--json-out",
        str(report_path),
    )
    assert "SUMMARY" in eval_proc.stdout
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["file_count"] == 4
    assert len(report["files"]) == 4
    for entry in report["files"]:
        for key in (
            "note_count",
            "duration_sec",
            "onset_rate",
            "chord_ge3_ratio",
            "top_voice_vel_lead",
            "mean_velocity",
            "pitch_class_entropy",
            "energy_arc",
            "energy_segments",
        ):
            assert key in entry

    # 6) Verify scripts/remote_run.py launch --use-profile-tokens --dry-run (and default off).
    dry_on_proc = _run_cli(
        "scripts/remote_run.py",
        "launch",
        "--remote-dir",
        "/tmp/nocturne_remote_test",
        "--train",
        "--use-profile-tokens",
        "--profile-dropout-prob",
        "0.3",
        "--all-profile-dropout-prob",
        "0.15",
        "--init-from",
        "checkpoints/stage4/best_inference.pt",
        "--dry-run",
    )
    assert "=== DRY RUN REMOTE SCRIPT ===" in dry_on_proc.stdout
    assert "--use-profile-tokens" in dry_on_proc.stdout
    assert "--profile-dropout-prob 0.3" in dry_on_proc.stdout
    assert "--all-profile-dropout-prob 0.15" in dry_on_proc.stdout
    assert "--init-from checkpoints/stage4/best_inference.pt" in dry_on_proc.stdout

    dry_off_proc = _run_cli(
        "scripts/remote_run.py",
        "launch",
        "--remote-dir",
        "/tmp/nocturne_remote_test",
        "--train",
        "--dry-run",
    )
    assert "=== DRY RUN REMOTE SCRIPT ===" in dry_off_proc.stdout
    assert "--use-profile-tokens" not in dry_off_proc.stdout

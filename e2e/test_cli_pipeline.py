"""Black-box E2E CLI pipeline tests for Nocturne v2 + Musical-Form Sections:
tokenize -> train (300-vocab legacy) -> auto-resume -> export -> vocab-extension warm-start
(300 -> 305 with SECTION_*) -> generate (uncond + style/CFG + auto-ending + prompt) -> evaluate.
"""

from __future__ import annotations

import json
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
            "Franz Liszt",
            "Train C",
            "train",
            2017,
            "2017/train_c.midi",
            (64, 68, 71, 76, 71, 68, 64, 59),
        ),
        (
            "Franz Liszt",
            "Train D",
            "train",
            2017,
            "2017/train_d.midi",
            (65, 69, 72, 77, 72, 69, 65, 60),
        ),
        (
            "Claude Debussy",
            "Val A",
            "validation",
            2016,
            "2016/val_a.midi",
            (60, 63, 67, 70, 67, 63, 60, 55),
        ),
        (
            "Claude Debussy",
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


def test_v2_cli_pipeline_tokenize_train_resume_export_generate_evaluate(tmp_path: Path) -> None:
    maestro_root = _create_mini_maestro(tmp_path / "maestro")
    token_dir = tmp_path / "tokens_v2"
    ckpt_dir = tmp_path / "checkpoints_v2"

    # 1) Tokenize MAESTRO splits with v2 Duration + Style tokenizer via CLI.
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
    assert meta["format_version"] == "v2"
    assert meta["tokenizer_config"]["version"] == "v2"
    assert meta["tokenizer_config"]["include_section_tokens"] is True
    assert meta["tokenizer_config"]["include_countdown_tokens"] is True
    assert meta["vocab_size"] == 308
    assert (token_dir / "train.styles.npy").is_file()
    assert meta["splits"]["train"]["style_counts"] == {
        "COMPOSER_CHOPIN": 2,
        "COMPOSER_LISZT": 2,
    }

    # 2) Train legacy 300-vocab v2 model (--no-section-tokens) with --random-crop,
    #    --time-stretch-range, --style-dropout-prob, and --gradient-checkpointing on CPU.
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
        "--no-section-tokens",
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
    latest_ckpt = ckpt_dir / "latest.pt"
    best_ckpt = ckpt_dir / "best.pt"
    best_inf_ckpt = ckpt_dir / "best_inference.pt"
    assert latest_ckpt.is_file()
    assert best_ckpt.is_file()
    assert best_inf_ckpt.is_file()
    assert (ckpt_dir / "metrics.jsonl").is_file()
    assert best_inf_ckpt.stat().st_size < best_ckpt.stat().st_size

    # 3) Auto-resume from latest.pt without explicit --resume.
    resume_proc = _run_cli(
        "scripts/train.py",
        *common_train_args,
        "--auto-resume",
        "--max-steps",
        "4",
    )
    assert "final_step=4" in resume_proc.stdout

    # 4) Standalone compact FP16 weight export CLI + two-stage vocab-extension warm-start:
    #    300 -> 305 (--no-countdown-tokens) and 305 -> 308 (with inline COUNTDOWN_30S/15S/5S).
    exported_ckpt = tmp_path / "exported_fp16.pt"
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

    warm_305_dir = tmp_path / "checkpoints_warm_305"
    warm_305_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(warm_305_dir),
        "--init-from",
        str(exported_ckpt),
        "--context-length",
        "32",
        "--no-countdown-tokens",
        "--random-crop",
        "--bos-sample-prob",
        "0.10",
        "--eos-sample-prob",
        "0.15",
        "--section-dropout-prob",
        "0.15",
        "--max-piece-tokens",
        "100",
        "--batch-size",
        "2",
        "--grad-accum-steps",
        "1",
        "--max-steps",
        "1",
        "--eval-interval",
        "1",
        "--eval-max-batches",
        "2",
        "--log-interval",
        "1",
        "--save-interval",
        "1",
        "--num-workers",
        "0",
        "--precision",
        "fp32",
        "--device",
        "cpu",
    )
    assert "Warm-starting weights" in warm_305_proc.stdout
    assert "vocab_ext=300->305" in warm_305_proc.stdout
    legacy_305_ckpt = warm_305_dir / "best_inference.pt"
    assert legacy_305_ckpt.is_file()

    warm_dir = tmp_path / "checkpoints_warm_308"
    warm_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(warm_dir),
        "--init-from",
        str(legacy_305_ckpt),
        "--context-length",
        "32",
        "--random-crop",
        "--bos-sample-prob",
        "0.10",
        "--eos-sample-prob",
        "0.15",
        "--section-dropout-prob",
        "0.15",
        "--countdown-dropout-prob",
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
    assert "vocab_ext=305->308" in warm_proc.stdout
    assert "steps=0->2" in warm_proc.stdout
    assert "final_step=2" in warm_proc.stdout
    assert (warm_dir / "latest.pt").is_file()
    section_inf_ckpt = warm_dir / "best_inference.pt"
    assert section_inf_ckpt.is_file()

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

    # 5) Unconditional multi-sample generation on 305-vocab section checkpoint with KV cache,
    #    sliding-window reset (max_new_tokens=40 > context_length=32), and sampling guards.
    gen_dir = tmp_path / "v2_out"
    gen_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(section_inf_ckpt),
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
    assert "section=SECTION_UNSPEC" in gen_proc.stdout
    for idx in range(2):
        _assert_valid_midi(gen_dir / f"sample_{idx:03d}.mid")

    # 6) Composer-conditioned generation with CFG + --auto-ending past max_seq_len.
    chopin_out = gen_dir / "chopin_cfg.mid"
    cfg_proc = _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(section_inf_ckpt),
        "--output",
        str(chopin_out),
        "--max-new-tokens",
        "40",
        "--min-new-tokens",
        "10",
        "--style",
        "chopin",
        "--auto-ending",
        "--target-ending-ratio",
        "0.75",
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
    assert "style=COMPOSER_CHOPIN" in cfg_proc.stdout
    assert "AUTO_ARC->ENDING@0.75" in cfg_proc.stdout
    assert "cfg_scale=1.8" in cfg_proc.stdout
    _assert_valid_midi(chopin_out)

    # 7) Prompt-MIDI continuation with style + section + --auto-ending + CFG,
    #    plus backward-compatible generation from legacy 300-vocab checkpoint.
    motif_path = tmp_path / "motif.mid"
    _write_piano_midi(motif_path, (60, 64, 67, 72))
    cont_out = tmp_path / "continuation_liszt.mid"
    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(section_inf_ckpt),
        "--prompt-midi",
        str(motif_path),
        "--prompt-max-tokens",
        "8",
        "--style",
        "liszt",
        "--section",
        "opening",
        "--auto-ending",
        "--target-ending-ratio",
        "0.75",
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
    _assert_valid_midi(cont_out, require_notes=True)

    legacy_out = tmp_path / "legacy_300.mid"
    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(exported_ckpt),
        "--output",
        str(legacy_out),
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
    _assert_valid_midi(legacy_out)

    legacy_305_out = tmp_path / "legacy_305.mid"
    _run_cli(
        "scripts/generate.py",
        "--checkpoint",
        str(legacy_305_ckpt),
        "--output",
        str(legacy_305_out),
        "--style",
        "chopin",
        "--target-duration-sec",
        "2.0",
        "--cfg-scale",
        "1.4",
        "--max-new-tokens",
        "16",
        "--no-eos",
        "--seed",
        "7",
        "--device",
        "cpu",
    )
    _assert_valid_midi(legacy_305_out)

    # 8) Verify greedy generation CLI with KV cache vs --no-cache under CFG + section prefixing
    #    + --auto-ending across both section transitions and a sliding-window reset,
    #    and verify real-time --target-duration-sec cached vs --no-cache equivalence (with prompt).
    cached_mid = tmp_path / "greedy_cfg_cached.mid"
    uncached_mid = tmp_path / "greedy_cfg_uncached.mid"
    for out_path, extra in ((cached_mid, ()), (uncached_mid, ("--no-cache",))):
        _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(section_inf_ckpt),
            "--output",
            str(out_path),
            "--style",
            "chopin",
            "--auto-ending",
            "--target-ending-ratio",
            "0.75",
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
    assert cached_mid.read_bytes() == uncached_mid.read_bytes()

    dur_cached_mid = tmp_path / "greedy_dur_cached.mid"
    dur_uncached_mid = tmp_path / "greedy_dur_uncached.mid"
    for out_path, extra in ((dur_cached_mid, ()), (dur_uncached_mid, ("--no-cache",))):
        dur_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(section_inf_ckpt),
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
            "--target-ending-ratio",
            "0.75",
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
        assert "target_duration_sec=1.5+countdown" in dur_proc.stdout
        assert "cd=1" in dur_proc.stdout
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
            "silence_ratio",
            "pitch_class_entropy",
            "silence_loop_flag",
            "repeated_pattern_flag",
        ):
            assert key in entry

    # 10) Black-box CPU DPO alignment pipeline: build_dpo_pairs -> train_dpo -> generate.
    dpo_pairs_pt = tmp_path / "dpo_pairs" / "pairs.pt"
    pairs_proc = _run_cli(
        "scripts/build_dpo_pairs.py",
        "--checkpoint",
        str(section_inf_ckpt),
        "--output",
        str(dpo_pairs_pt),
        "--styles",
        "chopin",
        "--prompt-midis",
        str(motif_path),
        "--prompt-styles",
        "liszt",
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

    dpo_ckpt_dir = tmp_path / "checkpoints_dpo"
    dpo_proc = _run_cli(
        "scripts/train_dpo.py",
        "--init-from",
        str(section_inf_ckpt),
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

    dpo_gen_mid = tmp_path / "dpo_generated.mid"
    _run_cli(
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
    _assert_valid_midi(dpo_gen_mid)


def test_long_context_rope_extension_and_length_tokens_e2e(tmp_path: Path) -> None:
    """Black-box CLI test: 300-vocab base -> Stage 1 (305 LENGTH_*, ctx 32->64, theta=50k)
    -> Stage 2 (ctx 64->128, theta=300k, balanced sampling) -> static --length generation.
    """
    maestro_root = _create_mini_maestro(tmp_path / "maestro")
    token_dir = tmp_path / "tokens_v2"
    _run_cli(
        "scripts/tokenize_maestro.py",
        "--data-dir",
        str(maestro_root),
        "--output-dir",
        str(token_dir),
    )

    # 1) Train a compact 300-vocab base checkpoint at ctx=32 (mirroring phase2_5_stage2_medium).
    base_dir = tmp_path / "ckpt_base_300"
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
        "--no-section-tokens",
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
    assert base_payload["model_config"]["vocab_size"] == 300
    assert base_payload["model_config"]["max_seq_len"] == 32

    # 2) Stage 1: warm-start 300 -> 305 (LENGTH_*), extend ctx 32 -> 64, theta 10k -> 50k.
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
        "--no-section-tokens",
        "--no-countdown-tokens",
        "--use-length-tokens",
        "--length-dropout-prob",
        "0.15",
        "--piece-sampling",
        "balanced",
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
    assert "vocab_ext=300->305" in stage1_proc.stdout
    assert "max_seq_len=32->64" in stage1_proc.stdout
    assert "rope_theta=10000->50000" in stage1_proc.stdout
    assert "sampling=balanced" in stage1_proc.stdout
    stage1_inf = stage1_dir / "best_inference.pt"
    assert stage1_inf.is_file()
    s1_payload = torch.load(stage1_inf, map_location="cpu", weights_only=False)
    assert s1_payload["model_config"]["vocab_size"] == 305
    assert s1_payload["model_config"]["max_seq_len"] == 64
    assert s1_payload["model_config"]["rope_theta"] == 50000.0
    assert s1_payload["tokenizer_config"]["include_length_tokens"] is True
    assert s1_payload["tokenizer_config"]["include_section_tokens"] is False
    assert s1_payload["tokenizer_config"]["include_countdown_tokens"] is False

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
        "--no-section-tokens",
        "--no-countdown-tokens",
        "--use-length-tokens",
        "--piece-sampling",
        "balanced",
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
    assert s2_payload["model_config"]["max_seq_len"] == 128
    assert s2_payload["model_config"]["rope_theta"] == 300000.0

    # 4) Single-window KV-cached vs uncached greedy parity with static LENGTH_MEDIUM + CFG.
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

    # 5) Legacy 300-vocab checkpoint rejects --length cleanly.
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/generate.py"),
            "--checkpoint",
            str(base_inf),
            "--output",
            str(tmp_path / "bad.mid"),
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
    assert bad_proc.returncode != 0
    assert "LENGTH_*" in bad_proc.stderr

    # 6) Warm-start 305 (LENGTH_*) -> 325 (LENGTH_* + ELAPSED_*) and verify
    #    prefix-only decaying CFG (--cfg-max-tokens) + live ELAPSED_* KV-cache parity.
    stage3_dir = tmp_path / "ckpt_stage3_clock"
    stage3_proc = _run_cli(
        "scripts/train.py",
        "--token-dir",
        str(token_dir),
        "--output-dir",
        str(stage3_dir),
        "--init-from",
        str(stage2_inf),
        "--context-length",
        "128",
        "--no-section-tokens",
        "--no-countdown-tokens",
        "--use-length-tokens",
        "--use-elapsed-tokens",
        "--elapsed-dropout-prob",
        "0.0",
        "--piece-sampling",
        "balanced",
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
    assert "vocab_ext=305->325" in stage3_proc.stdout
    stage3_inf = stage3_dir / "best_inference.pt"
    assert stage3_inf.is_file()
    s3_payload = torch.load(stage3_inf, map_location="cpu", weights_only=False)
    assert s3_payload["model_config"]["vocab_size"] == 325
    assert s3_payload["tokenizer_config"]["include_length_tokens"] is True
    assert s3_payload["tokenizer_config"]["include_elapsed_tokens"] is True

    # Seed a ~29.5s prompt so generation quickly crosses the 30s ELAPSED_30S mark.
    long_prompt_path = tmp_path / "prompt_29s.mid"
    long_midi = mido.MidiFile(ticks_per_beat=500)
    long_track = mido.MidiTrack()
    long_midi.tracks.append(long_track)
    long_track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    long_track.append(mido.Message("note_on", note=60, velocity=80, time=0))
    long_track.append(mido.Message("note_off", note=60, velocity=0, time=500))
    long_track.append(mido.Message("note_on", note=64, velocity=80, time=29_000))
    long_track.append(mido.Message("note_off", note=64, velocity=0, time=200))
    long_track.append(mido.MetaMessage("end_of_track", time=0))
    long_midi.save(str(long_prompt_path))

    cfg_cached_mid = tmp_path / "clock_cfg_cached.mid"
    cfg_uncached_mid = tmp_path / "clock_cfg_uncached.mid"
    for out_path, extra in ((cfg_cached_mid, ()), (cfg_uncached_mid, ("--no-cache",))):
        clock_proc = _run_cli(
            "scripts/generate.py",
            "--checkpoint",
            str(stage3_inf),
            "--prompt-midi",
            str(long_prompt_path),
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
            "--device",
            "cpu",
            *extra,
        )
        assert "length=LENGTH_MEDIUM+elapsed" in clock_proc.stdout
        assert "cfg_scale=1.4->1.0@12" in clock_proc.stdout
        _assert_valid_midi(out_path)
    assert cfg_cached_mid.read_bytes() == cfg_uncached_mid.read_bytes()

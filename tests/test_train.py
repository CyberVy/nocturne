"""CPU smoke and unit tests for the mixed-precision resumable training loop."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from nocturne.data.dataset import save_dataset_metadata, write_split_shard
from nocturne.generate import GenerationConfig, generate_tokens, load_checkpoint_for_generation
from nocturne.model import ModelConfig
from nocturne.tokenizer import BOS_TOKEN_ID, EOS_TOKEN_ID, PianoTokenizer
from nocturne.train import TrainConfig, get_lr, load_checkpoint, train


def _build_tiny_token_dir(tmp_path: Path) -> tuple[Path, PianoTokenizer]:
    tokenizer = PianoTokenizer()
    token_dir = tmp_path / "tokens"

    pattern = [
        tokenizer.name_to_token("VELOCITY_16"),
        tokenizer.name_to_token("NOTE_ON_60"),
        tokenizer.name_to_token("TIME_SHIFT_100ms"),
        tokenizer.name_to_token("NOTE_OFF_60"),
        tokenizer.name_to_token("NOTE_ON_64"),
        tokenizer.name_to_token("TIME_SHIFT_100ms"),
        tokenizer.name_to_token("NOTE_OFF_64"),
        tokenizer.name_to_token("NOTE_ON_67"),
        tokenizer.name_to_token("TIME_SHIFT_100ms"),
        tokenizer.name_to_token("NOTE_OFF_67"),
    ]
    train_seqs = [[BOS_TOKEN_ID, *(pattern * 6), EOS_TOKEN_ID] for _ in range(8)]
    val_seqs = [[BOS_TOKEN_ID, *(pattern * 5), EOS_TOKEN_ID] for _ in range(3)]

    train_stats = write_split_shard(token_dir, "train", train_seqs, tokenizer.vocab_size)
    val_stats = write_split_shard(token_dir, "validation", val_seqs, tokenizer.vocab_size)
    save_dataset_metadata(
        token_dir,
        tokenizer=tokenizer,
        splits={"train": train_stats, "validation": val_stats},
    )
    return token_dir, tokenizer


def test_warmup_cosine_lr_schedule() -> None:
    cfg = TrainConfig(
        token_dir="dummy",
        output_dir="dummy_out",
        max_steps=100,
        warmup_steps=10,
        learning_rate=1e-3,
        min_lr=1e-4,
    )
    assert get_lr(0, cfg) == pytest.approx(1e-4)
    assert get_lr(9, cfg) == pytest.approx(1e-3)
    assert get_lr(10, cfg) == pytest.approx(1e-3)
    mid_lr = get_lr(55, cfg)
    assert 1e-4 < mid_lr < 1e-3
    assert get_lr(100, cfg) == pytest.approx(1e-4)
    assert get_lr(150, cfg) == pytest.approx(1e-4)


def test_cpu_train_save_resume_and_generation_interop(tmp_path: Path) -> None:
    token_dir, tokenizer = _build_tiny_token_dir(tmp_path)
    out_dir = tmp_path / "ckpt"

    tiny_model_cfg = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=32,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.0,
    )

    # Phase 1: run 2 training steps on CPU and save latest.pt + best.pt.
    cfg_phase1 = TrainConfig(
        token_dir=str(token_dir),
        output_dir=str(out_dir),
        context_length=32,
        pitch_shift_range=2,
        batch_size=2,
        grad_accum_steps=2,
        max_steps=2,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        precision="fp32",
        eval_interval=2,
        eval_max_batches=2,
        log_interval=1,
        save_interval=2,
        num_workers=0,
        seed=123,
        device="cpu",
    )
    res1 = train(cfg_phase1, model_config=tiny_model_cfg)

    assert res1.final_step == 2
    assert res1.latest_checkpoint.is_file()
    assert res1.best_checkpoint is not None and res1.best_checkpoint.is_file()
    assert res1.metrics_path.is_file()

    ckpt1 = load_checkpoint(res1.latest_checkpoint, map_location="cpu")
    for required_key in (
        "model_state_dict",
        "optimizer_state_dict",
        "step",
        "best_val_loss",
        "model_config",
        "tokenizer_config",
        "train_config",
    ):
        assert required_key in ckpt1
    assert ckpt1["step"] == 2

    # Phase 2: resume from latest.pt and continue to step 4.
    cfg_phase2 = TrainConfig(
        token_dir=str(token_dir),
        output_dir=str(out_dir),
        context_length=32,
        pitch_shift_range=2,
        batch_size=2,
        grad_accum_steps=2,
        max_steps=4,
        learning_rate=1e-3,
        min_lr=1e-4,
        warmup_steps=1,
        precision="fp32",
        eval_interval=2,
        eval_max_batches=2,
        log_interval=1,
        save_interval=2,
        num_workers=0,
        seed=123,
        device="cpu",
    )
    res2 = train(cfg_phase2, resume_from=res1.latest_checkpoint)

    assert res2.final_step == 4
    ckpt2 = load_checkpoint(res2.latest_checkpoint, map_location="cpu")
    assert ckpt2["step"] == 4

    records = [
        json.loads(line)
        for line in res2.metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    train_steps = [r["step"] for r in records if r["type"] == "train"]
    assert train_steps == [1, 2, 3, 4]

    # Verify best.pt loads directly into nocturne.generate without glue code.
    gen_model, gen_tokenizer = load_checkpoint_for_generation(
        res2.best_checkpoint, device="cpu"
    )
    generated = generate_tokens(
        gen_model,
        config=GenerationConfig(max_new_tokens=16, temperature=1.0, top_k=10, seed=7),
    )
    assert len(generated) == 1
    assert generated[0][0] == BOS_TOKEN_ID
    assert gen_tokenizer.decode_to_midi(generated[0]) is not None


def test_train_cli_smoke(tmp_path: Path) -> None:
    token_dir, _ = _build_tiny_token_dir(tmp_path)
    out_dir = tmp_path / "cli_run"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/train.py",
            "--token-dir",
            str(token_dir),
            "--output-dir",
            str(out_dir),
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
            "--eval-interval",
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "latest.pt").is_file()
    assert (out_dir / "best.pt").is_file()
    assert "final_step=2" in proc.stdout

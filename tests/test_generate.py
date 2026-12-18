"""Local CPU unit tests for autoregressive MIDI generation and CLI."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from types import ModuleType

import mido
import pytest
import torch
import torch.nn.functional as F

from nocturne.generate import (
    GenerationConfig,
    encode_prompt_midi,
    filter_logits,
    generate_tokens,
    load_checkpoint_for_generation,
    sample_next_token,
)
from nocturne.model import ModelConfig, PianoTransformer
from nocturne.tokenizer import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    PianoTokenizer,
    TokenizerConfig,
)


def _load_generate_script() -> ModuleType:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "generate.py"
    spec = importlib.util.spec_from_file_location("generate_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny_model_config(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "vocab_size": PianoTokenizer().vocab_size,
        "max_seq_len": 16,
        "d_model": 32,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 64,
        "dropout": 0.0,
        "bias": False,
        "pad_token_id": PAD_TOKEN_ID,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def _write_sample_motif_midi(path: Path) -> Path:
    """Create a short playable solo-piano MIDI motif for continuation tests."""
    midi = mido.MidiFile(ticks_per_beat=500)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    track.append(mido.Message("control_change", control=64, value=127, time=0))
    for pitch in (60, 64, 67, 72):
        track.append(mido.Message("note_on", note=pitch, velocity=76, time=40))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=120))
    track.append(mido.Message("control_change", control=64, value=0, time=20))
    track.append(mido.MetaMessage("end_of_track", time=0))
    midi.save(str(path))
    return path


class _FixedLogitsModel(PianoTransformer):
    """Tiny PianoTransformer subclass that returns caller-controlled next-step logits."""

    def __init__(self, config: ModelConfig, per_batch_logits: torch.Tensor) -> None:
        super().__init__(config)
        self._per_batch_logits = per_batch_logits
        self.seen_context_lengths: list[int] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"Exceeded max_seq_len: {seq_len} > {self.config.max_seq_len}")
        self.seen_context_lengths.append(seq_len)
        base = self._per_batch_logits.to(device=input_ids.device)
        if base.ndim == 1:
            logits = base.view(1, 1, -1).expand(batch_size, seq_len, -1).clone()
        else:
            logits = base.unsqueeze(1).expand(batch_size, seq_len, -1).clone()
        return logits, None


def test_generation_config_validation_and_serialization() -> None:
    cfg = GenerationConfig(
        max_new_tokens=64,
        min_new_tokens=4,
        temperature=0.9,
        top_k=32,
        top_p=0.95,
        seed=123,
        allow_eos=True,
    )
    assert GenerationConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError, match="min_new_tokens"):
        GenerationConfig(min_new_tokens=-1)
    with pytest.raises(ValueError, match="temperature"):
        GenerationConfig(temperature=-0.1)
    with pytest.raises(ValueError, match="top_k"):
        GenerationConfig(top_k=0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=0.0)
    with pytest.raises(ValueError, match="top_p"):
        GenerationConfig(top_p=1.1)


def test_filter_logits_and_sampling_filters() -> None:
    # 1) Forbidden token masking happens before top-k / greedy selection.
    logits = torch.tensor([[100.0, 2.0, 5.0, 3.0, 1.0]])
    greedy = sample_next_token(logits, temperature=0.0, forbidden_token_ids=[0])
    assert int(greedy.item()) == 2

    top_k_filtered = filter_logits(logits, temperature=1.0, top_k=2, forbidden_token_ids=[0])
    assert math.isinf(float(top_k_filtered[0, 0])) and float(top_k_filtered[0, 0]) < 0
    kept_indices = torch.isfinite(top_k_filtered[0]).nonzero(as_tuple=False).squeeze(-1).tolist()
    assert sorted(kept_indices) == [2, 3]

    # 2) Temperature scaling sharpens logits for lower temperatures.
    raw = torch.tensor([[1.0, 2.0, 3.0]])
    cool_probs = F.softmax(filter_logits(raw, temperature=0.5), dim=-1)
    warm_probs = F.softmax(filter_logits(raw, temperature=2.0), dim=-1)
    assert float(cool_probs[0, 2]) > float(warm_probs[0, 2])

    # 3) Exact nucleus (top-p) filtering on known probabilities [0.5, 0.25, 0.15, 0.10].
    probs = torch.tensor([[0.5, 0.25, 0.15, 0.10]])
    log_probs = torch.log(probs)
    nucleus_75 = filter_logits(log_probs, temperature=1.0, top_p=0.75)
    kept_75 = torch.isfinite(nucleus_75[0]).nonzero(as_tuple=False).squeeze(-1).tolist()
    assert kept_75 == [0, 1]

    # Very small top_p still retains the single top token.
    nucleus_tiny = filter_logits(log_probs, temperature=1.0, top_p=0.05)
    kept_tiny = torch.isfinite(nucleus_tiny[0]).nonzero(as_tuple=False).squeeze(-1).tolist()
    assert kept_tiny == [0]

    # 4) Repeated multinomial sampling never emits masked/filtered-out tokens.
    gen = torch.Generator().manual_seed(7)
    sampled = {
        int(
            sample_next_token(
                logits,
                temperature=1.0,
                top_k=2,
                forbidden_token_ids=[0],
                generator=gen,
            ).item()
        )
        for _ in range(50)
    }
    assert sampled.issubset({2, 3})


def test_unconditional_generation_determinism_pad_masking_and_eval_restore() -> None:
    torch.manual_seed(0)
    model = PianoTransformer(_tiny_model_config(max_seq_len=16))
    model.train()

    cfg_a = GenerationConfig(
        max_new_tokens=12,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
        seed=42,
        allow_eos=False,
    )
    run1 = generate_tokens(model, config=cfg_a, num_samples=2, device="cpu")
    run2 = generate_tokens(model, config=cfg_a, num_samples=2, device="cpu")
    assert run1 == run2
    assert len(run1) == 2
    assert all(seq[0] == BOS_TOKEN_ID and len(seq) == 13 for seq in run1)
    assert model.training is True

    cfg_b = GenerationConfig(
        max_new_tokens=12,
        temperature=1.0,
        top_k=20,
        top_p=0.95,
        seed=99,
        allow_eos=False,
    )
    run3 = generate_tokens(model, config=cfg_b, num_samples=2, device="cpu")
    assert run3 != run1

    # Even when logits overwhelmingly prefer PAD_TOKEN_ID, PAD is never emitted.
    cfg = _tiny_model_config(max_seq_len=8)
    pad_biased = torch.full((cfg.vocab_size,), -10.0)
    pad_biased[PAD_TOKEN_ID] = 100.0
    pad_biased[5] = 1.0
    fixed_model = _FixedLogitsModel(cfg, pad_biased)

    out = generate_tokens(
        fixed_model,
        config=GenerationConfig(max_new_tokens=6, temperature=1.0, seed=0, allow_eos=False),
    )
    assert out[0] == [BOS_TOKEN_ID] + [5] * 6
    assert PAD_TOKEN_ID not in out[0]


def test_eos_early_stopping_min_new_tokens_and_batch_trimming() -> None:
    cfg = _tiny_model_config(max_seq_len=16)
    eos_biased = torch.full((cfg.vocab_size,), -10.0)
    eos_biased[EOS_TOKEN_ID] = 50.0
    eos_biased[10] = 5.0
    model = _FixedLogitsModel(cfg, eos_biased)

    # Immediate EOS early stop: only 1 forward step executed.
    early = generate_tokens(
        model,
        config=GenerationConfig(max_new_tokens=10, temperature=0.0, allow_eos=True),
    )
    assert early == [[BOS_TOKEN_ID, EOS_TOKEN_ID]]
    assert len(model.seen_context_lengths) == 1

    # min_new_tokens suppresses EOS for the first 4 generated tokens, then stops at step 5.
    model.seen_context_lengths.clear()
    delayed = generate_tokens(
        model,
        config=GenerationConfig(
            max_new_tokens=10,
            min_new_tokens=4,
            temperature=0.0,
            allow_eos=True,
        ),
    )
    assert delayed == [[BOS_TOKEN_ID, 10, 10, 10, 10, EOS_TOKEN_ID]]
    assert len(model.seen_context_lengths) == 5

    # allow_eos=False suppresses EOS for the entire generation.
    suppressed = generate_tokens(
        model,
        config=GenerationConfig(max_new_tokens=5, temperature=0.0, allow_eos=False),
    )
    assert suppressed == [[BOS_TOKEN_ID, 10, 10, 10, 10, 10]]

    # Batch generation: row 0 stops on EOS at step 1 while row 1 continues without leaking PAD.
    batch_logits = torch.full((2, cfg.vocab_size), -10.0)
    batch_logits[0, EOS_TOKEN_ID] = 50.0
    batch_logits[1, 12] = 50.0
    batch_model = _FixedLogitsModel(cfg, batch_logits)
    batch_out = generate_tokens(
        batch_model,
        prompt_tokens=torch.tensor([[BOS_TOKEN_ID, 7], [BOS_TOKEN_ID, 8]]),
        config=GenerationConfig(max_new_tokens=4, temperature=0.0, allow_eos=True),
    )
    assert batch_out[0] == [BOS_TOKEN_ID, 7, EOS_TOKEN_ID]
    assert batch_out[1] == [BOS_TOKEN_ID, 8, 12, 12, 12, 12]
    assert PAD_TOKEN_ID not in batch_out[0]
    assert PAD_TOKEN_ID not in batch_out[1]


def test_sliding_window_context_cropping() -> None:
    cfg = _tiny_model_config(max_seq_len=6)
    logits = torch.full((cfg.vocab_size,), -10.0)
    logits[15] = 10.0
    model = _FixedLogitsModel(cfg, logits)

    # 1) Unconditional sequence grows past max_seq_len=6 cleanly.
    uncond = generate_tokens(
        model,
        config=GenerationConfig(max_new_tokens=10, temperature=0.0, allow_eos=False),
    )
    assert len(uncond[0]) == 11
    assert max(model.seen_context_lengths) == cfg.max_seq_len
    assert model.seen_context_lengths == [1, 2, 3, 4, 5, 6, 6, 6, 6, 6]

    # 2) Prompt already longer than max_seq_len=6 is cropped per step while preserving full output.
    model.seen_context_lengths.clear()
    long_prompt = [BOS_TOKEN_ID, 3, 4, 5, 6, 7, 8, 9, 10]
    cont = generate_tokens(
        model,
        prompt_tokens=long_prompt,
        config=GenerationConfig(max_new_tokens=4, temperature=0.0, allow_eos=False),
    )
    assert cont[0] == long_prompt + [15, 15, 15, 15]
    assert model.seen_context_lengths == [6, 6, 6, 6]


def test_prompt_midi_continuation_and_valid_midi_decoding(tmp_path: Path) -> None:
    tokenizer = PianoTokenizer()
    motif_path = _write_sample_motif_midi(tmp_path / "motif.mid")

    full_prompt = encode_prompt_midi(motif_path, tokenizer)
    assert full_prompt[0] == BOS_TOKEN_ID
    assert EOS_TOKEN_ID not in full_prompt
    assert len(full_prompt) > 8

    cropped_prompt = encode_prompt_midi(motif_path, tokenizer, max_tokens=8)
    assert cropped_prompt == full_prompt[:8]

    torch.manual_seed(11)
    model = PianoTransformer(_tiny_model_config(max_seq_len=16))
    sequences = generate_tokens(
        model,
        prompt_tokens=cropped_prompt,
        config=GenerationConfig(
            max_new_tokens=20,
            temperature=1.0,
            top_k=32,
            top_p=0.95,
            seed=123,
            allow_eos=False,
        ),
    )
    generated = sequences[0]
    assert generated[: len(cropped_prompt)] == cropped_prompt
    assert len(generated) == len(cropped_prompt) + 20
    assert PAD_TOKEN_ID not in generated

    out_midi_path = tokenizer.decode_to_file(generated, tmp_path / "continuation.mid")
    reloaded = mido.MidiFile(str(out_midi_path))
    note_ons = [msg for msg in reloaded.tracks[0] if msg.type == "note_on" and msg.velocity > 0]
    note_offs = [msg for msg in reloaded.tracks[0] if msg.type == "note_off"]
    assert len(note_ons) >= 1
    assert len(note_ons) == len(note_offs)


def test_checkpoint_contract_and_cli_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(5)
    model_cfg = _tiny_model_config(max_seq_len=16)
    model = PianoTransformer(model_cfg)
    tok_cfg = TokenizerConfig()

    # 1) Full checkpoint payload (with tokenizer_config).
    ckpt_with_tok = tmp_path / "with_tok.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.to_dict(),
            "tokenizer_config": tok_cfg.to_dict(),
        },
        ckpt_with_tok,
    )
    loaded_model, loaded_tokenizer = load_checkpoint_for_generation(ckpt_with_tok, device="cpu")
    assert loaded_model.config == model_cfg
    assert loaded_tokenizer.config == tok_cfg
    for key, value in model.state_dict().items():
        assert torch.equal(loaded_model.state_dict()[key], value)

    # 2) Minimal checkpoint payload (tokenizer_config omitted -> defaults to TokenizerConfig()).
    ckpt_no_tok = tmp_path / "no_tok.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.to_dict(),
        },
        ckpt_no_tok,
    )
    _, default_tokenizer = load_checkpoint_for_generation(ckpt_no_tok, device="cpu")
    assert default_tokenizer.config == TokenizerConfig()

    # 3) Mismatched vocab_size is rejected clearly.
    bad_cfg = _tiny_model_config(vocab_size=32)
    bad_model = PianoTransformer(bad_cfg)
    bad_ckpt = tmp_path / "bad_vocab.pt"
    torch.save(
        {
            "model_state_dict": bad_model.state_dict(),
            "model_config": bad_cfg.to_dict(),
        },
        bad_ckpt,
    )
    with pytest.raises(ValueError, match="vocab_size"):
        load_checkpoint_for_generation(bad_ckpt, device="cpu")

    # 4) Output path resolution helpers.
    generate_script = _load_generate_script()
    assert generate_script.resolve_output_paths(Path("out/song.mid"), 1) == [Path("out/song.mid")]
    assert generate_script.resolve_output_paths(Path("out/song.mid"), 2) == [
        Path("out/song_000.mid"),
        Path("out/song_001.mid"),
    ]
    assert generate_script.resolve_output_paths(Path("out/dir"), 2) == [
        Path("out/dir/sample_000.mid"),
        Path("out/dir/sample_001.mid"),
    ]

    # 5) End-to-end CLI: unconditional single, multi-sample, and prompt continuation.
    single_out = tmp_path / "single.mid"
    rc = generate_script.main(
        [
            "--checkpoint",
            str(ckpt_with_tok),
            "--output",
            str(single_out),
            "--max-new-tokens",
            "12",
            "--temperature",
            "0.9",
            "--top-k",
            "24",
            "--top-p",
            "0.95",
            "--seed",
            "7",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert single_out.is_file()
    assert len(mido.MidiFile(str(single_out)).tracks) == 1

    batch_dir = tmp_path / "batch_out"
    rc = generate_script.main(
        [
            "--checkpoint",
            str(ckpt_no_tok),
            "--output",
            str(batch_dir),
            "--num-samples",
            "2",
            "--max-new-tokens",
            "10",
            "--no-eos",
            "--seed",
            "9",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    for idx in range(2):
        sample_file = batch_dir / f"sample_{idx:03d}.mid"
        assert sample_file.is_file()
        assert len(mido.MidiFile(str(sample_file)).tracks) == 1

    motif_path = _write_sample_motif_midi(tmp_path / "cli_motif.mid")
    cont_out = tmp_path / "cli_cont.mid"
    rc = generate_script.main(
        [
            "--checkpoint",
            str(ckpt_with_tok),
            "--prompt-midi",
            str(motif_path),
            "--prompt-max-tokens",
            "8",
            "--output",
            str(cont_out),
            "--max-new-tokens",
            "12",
            "--min-new-tokens",
            "4",
            "--seed",
            "11",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert cont_out.is_file()
    reloaded = mido.MidiFile(str(cont_out))
    assert any(msg.type == "note_on" and msg.velocity > 0 for msg in reloaded.tracks[0])

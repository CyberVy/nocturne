"""Unit tests for the minimal transparent Decoder-only Piano Transformer."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from nocturne.model import MODEL_PRESETS, ModelConfig, PianoTransformer
from nocturne.tokenizer import PAD_TOKEN_ID, PianoTokenizer


def _tiny_config(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "vocab_size": PianoTokenizer().vocab_size,
        "max_seq_len": 32,
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 256,
        "dropout": 0.0,
        "bias": False,
        "pad_token_id": PAD_TOKEN_ID,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def test_model_config_serialization_validation_and_presets() -> None:
    cfg = ModelConfig.from_preset("base")
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg

    custom = ModelConfig.from_preset("small", max_seq_len=512, dropout=0.05)
    assert custom.max_seq_len == 512
    assert custom.dropout == 0.05
    assert custom.d_model == MODEL_PRESETS["small"]["d_model"]

    with pytest.raises(ValueError, match="Unknown model preset"):
        ModelConfig.from_preset("giant")
    with pytest.raises(ValueError, match="divisible"):
        _tiny_config(d_model=65, n_heads=4)
    with pytest.raises(ValueError, match="dropout"):
        _tiny_config(dropout=1.0)
    with pytest.raises(ValueError, match="pad_token_id"):
        _tiny_config(vocab_size=10, pad_token_id=10)

    # All named presets must sit cleanly within the 10M-30M target parameter band.
    preset_counts: dict[str, int] = {}
    for name in ("small", "base", "medium"):
        preset_cfg = ModelConfig.from_preset(name)
        with torch.device("meta"):
            model = PianoTransformer(preset_cfg)
        param_count = model.count_parameters()
        preset_counts[name] = param_count
        assert 10_000_000 <= param_count <= 30_000_000

    assert preset_counts["small"] < preset_counts["base"] < preset_counts["medium"]


def test_forward_logits_shape_tied_weights_and_parameter_count() -> None:
    cfg = _tiny_config(bias=False)
    model = PianoTransformer(cfg)

    # Input token embedding and output LM head share the exact same weight parameter.
    assert model.lm_head.weight is model.token_embedding.weight
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()

    # Exact analytical unique parameter count (bias=False, tied token embedding/LM head).
    per_block = (
        (3 * cfg.d_model * cfg.d_model)  # qkv_proj
        + (cfg.d_model * cfg.d_model)  # out_proj
        + (cfg.d_model * cfg.d_ff)  # fc_in
        + (cfg.d_ff * cfg.d_model)  # fc_out
        + (2 * cfg.d_model)  # ln_1 + ln_2 weights
    )
    expected_total = (
        cfg.vocab_size * cfg.d_model  # tied token_embedding / lm_head
        + cfg.max_seq_len * cfg.d_model  # position_embedding
        + cfg.n_layers * per_block
        + cfg.d_model  # ln_final weight
    )
    assert model.count_parameters() == expected_total
    assert (
        model.count_parameters(exclude_position_embedding=True)
        == expected_total - cfg.max_seq_len * cfg.d_model
    )

    # Works for single-token sequences as well as full context length.
    for seq_len in (1, 13, cfg.max_seq_len):
        input_ids = torch.randint(1, cfg.vocab_size, (2, seq_len))
        logits, loss = model(input_ids)
        assert logits.shape == (2, seq_len, cfg.vocab_size)
        assert loss is None

    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.randint(1, cfg.vocab_size, (1, cfg.max_seq_len + 1)))
    with pytest.raises(ValueError, match="targets shape"):
        model(
            torch.randint(1, cfg.vocab_size, (2, 8)),
            torch.randint(1, cfg.vocab_size, (2, 7)),
        )


def test_loss_ignores_pad_tokens() -> None:
    torch.manual_seed(0)
    cfg = _tiny_config()
    model = PianoTransformer(cfg)
    model.eval()

    input_ids = torch.randint(1, cfg.vocab_size, (2, 12))
    targets = torch.randint(1, cfg.vocab_size, (2, 12))
    targets[:, -4:] = PAD_TOKEN_ID

    logits, loss = model(input_ids, targets)
    assert loss is not None
    expected_loss = F.cross_entropy(
        logits.reshape(-1, cfg.vocab_size),
        targets.reshape(-1),
        ignore_index=PAD_TOKEN_ID,
    )
    assert torch.allclose(loss, expected_loss)

    # Perturbing inputs at trailing positions whose targets are PAD must not affect loss
    # (because causal attention prevents trailing inputs from affecting earlier logits,
    # and trailing targets are ignored by ignore_index=PAD_TOKEN_ID).
    perturbed_inputs = input_ids.clone()
    perturbed_inputs[:, -4:] = torch.randint(1, cfg.vocab_size, (2, 4))
    _, perturbed_loss = model(perturbed_inputs, targets)
    assert perturbed_loss is not None
    assert torch.allclose(loss, perturbed_loss, atol=1e-6, rtol=1e-6)


def test_strict_causal_invariance() -> None:
    torch.manual_seed(7)
    cfg = _tiny_config(dropout=0.1)
    model = PianoTransformer(cfg)
    model.eval()

    batch_size, seq_len = 2, 16
    base_tokens = torch.randint(1, cfg.vocab_size, (batch_size, seq_len))
    base_logits, _ = model(base_tokens)

    # Mutating future tokens at positions >= split_idx must never affect logits at < split_idx.
    for split_idx in (1, 5, 11, seq_len - 1):
        mutated = base_tokens.clone()
        mutated[:, split_idx:] = (mutated[:, split_idx:] + 17) % (cfg.vocab_size - 1) + 1
        mutated_logits, _ = model(mutated)

        assert torch.allclose(
            base_logits[:, :split_idx],
            mutated_logits[:, :split_idx],
            atol=1e-6,
            rtol=1e-6,
        )
        # Sanity check that future logits actually changed.
        assert not torch.allclose(base_logits[:, split_idx:], mutated_logits[:, split_idx:])

    # Gradient causality check: a loss computed only at position t must send zero gradient
    # to positional embeddings at positions > t.
    model.zero_grad(set_to_none=True)
    logits, _ = model(base_tokens)
    cutoff = 6
    logits[:, :cutoff, :].sum().backward()
    pos_grad = model.position_embedding.weight.grad
    assert pos_grad is not None
    assert torch.count_nonzero(pos_grad[cutoff:seq_len]).item() == 0
    assert torch.count_nonzero(pos_grad[:cutoff]).item() > 0


def test_configure_optimizers_weight_decay_groups() -> None:
    cfg = _tiny_config(bias=True)
    model = PianoTransformer(cfg)
    optimizer = model.configure_optimizers(weight_decay=0.1, learning_rate=3e-4, device_type="cpu")

    assert len(optimizer.param_groups) == 2
    decay_group, no_decay_group = optimizer.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    decay_ids = {id(p) for p in decay_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    all_trainable_ids = {id(p) for p in model.parameters() if p.requires_grad}

    assert decay_ids.isdisjoint(no_decay_ids)
    assert decay_ids | no_decay_ids == all_trainable_ids
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])


def test_single_batch_overfit_convergence_on_cpu() -> None:
    torch.manual_seed(42)
    cfg = _tiny_config(max_seq_len=24, d_model=64, n_heads=4, n_layers=2, d_ff=256, dropout=0.0)
    model = PianoTransformer(cfg)
    optimizer = model.configure_optimizers(weight_decay=0.0, learning_rate=5e-3, device_type="cpu")

    # Synthetic sequence batch with distinct starting tokens (so every prefix is
    # uniquely identifiable under causal attention) and trailing PAD targets.
    seq = torch.randint(1, cfg.vocab_size, (4, 25))
    seq[:, 0] = torch.arange(1, 5)
    input_ids = seq[:, :-1]
    targets = seq[:, 1:].clone()
    targets[2:, -4:] = PAD_TOKEN_ID

    model.train()
    _, initial_loss = model(input_ids, targets)
    assert initial_loss is not None
    # Initial cross-entropy on uniform random logits should be close to ln(vocab_size).
    assert initial_loss.item() > math.log(cfg.vocab_size) * 0.7

    final_loss_value = initial_loss.item()
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(input_ids, targets)
        assert loss is not None
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss_value = loss.item()

    assert final_loss_value < 0.05

    model.eval()
    with torch.no_grad():
        logits, _ = model(input_ids)
        predictions = logits.argmax(dim=-1)
        valid_mask = targets != PAD_TOKEN_ID
        accuracy = (predictions[valid_mask] == targets[valid_mask]).float().mean().item()
    assert accuracy >= 0.99


def test_mixed_precision_bf16_forward_cpu() -> None:
    torch.manual_seed(1)
    cfg = _tiny_config()
    model = PianoTransformer(cfg)
    input_ids = torch.randint(1, cfg.vocab_size, (2, 16))
    targets = torch.randint(1, cfg.vocab_size, (2, 16))

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        logits, loss = model(input_ids, targets)

    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None
    assert torch.isfinite(logits).all()
    assert torch.isfinite(loss)

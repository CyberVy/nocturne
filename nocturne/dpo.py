"""Transparent pure-PyTorch Direct Preference Optimization (DPO) for PianoTransformer.

Single concern owner for:
  - Musical quality & duration/EOS scoring of candidate MIDI token sequences
  - Preference pair schema & serialization (.pt + human-readable .jsonl manifest)
  - Token-level log-probability computation over generated music tokens (masking
    PAD, BOS, STYLE_*, SECTION_*, prompt prefix, and COUNTDOWN_* tokens)
  - Pure-PyTorch DPO loss with frozen reference model and optional chosen NLL regularizer
  - Single-GPU and native PyTorch DDP DPO training loop with MAESTRO val-loss monitoring
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from nocturne.data.dataset import PianoSequenceDataset
from nocturne.generate import compute_sequence_duration_sec
from nocturne.metrics import MetricThresholds, analyze_midi
from nocturne.model import ModelConfig, PianoTransformer
from nocturne.tokenizer import PAD_TOKEN_ID, PianoTokenizer, TokenizerConfig
from nocturne.train import (
    _autocast_context,
    _create_grad_scaler,
    _init_distributed,
    _seed_everything,
    _upcast_state_dict_to_fp32,
    evaluate,
    load_checkpoint,
    resolve_precision,
    save_inference_checkpoint,
)


@dataclass(frozen=True)
class CandidateScore:
    """Decomposed objective musical-quality and duration/EOS score for a candidate sequence."""

    total: float
    eos_term: float
    duration_term: float
    entropy_term: float
    polyphony_term: float
    density_term: float
    silence_penalty: float
    collapse_penalty: float
    ended_with_eos: bool
    duration_sec: float
    target_duration_sec: float | None
    note_count: int
    pitch_class_entropy: float
    silence_ratio: float
    mean_polyphony: float
    repeated_pattern_flag: bool
    silence_loop_flag: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_candidate_sequence(
    token_ids: Sequence[int],
    tokenizer: PianoTokenizer,
    *,
    target_duration_sec: float | None = None,
    thresholds: MetricThresholds | None = None,
) -> CandidateScore:
    """Score a generated v2 token sequence on organic EOS, duration adherence, and musicality."""
    ended_with_eos = bool(token_ids and int(token_ids[-1]) == tokenizer.eos_id)
    elapsed_sec = compute_sequence_duration_sec(token_ids, tokenizer)
    midi = tokenizer.decode_to_midi(token_ids)
    metrics = analyze_midi(midi, thresholds=thresholds)

    # Gate the EOS bonus against ultra-short premature endings when a target duration is set.
    if ended_with_eos:
        if target_duration_sec is not None and elapsed_sec < 0.55 * target_duration_sec:
            eos_term = 0.0
        else:
            eos_term = 2.0
    else:
        eos_term = -2.0

    if target_duration_sec is not None and target_duration_sec > 0.0:
        rel_err = abs(elapsed_sec - target_duration_sec) / target_duration_sec
        raw_dur = 2.0 * max(0.0, 1.0 - rel_err / 0.35) - 1.5 * max(0.0, rel_err - 0.35)
        duration_term = max(-2.0, min(2.0, raw_dur))
    else:
        duration_term = 0.0

    # Reward rich harmonic variety up to healthy Classical/Romantic entropy (~3.35 bits).
    entropy_term = (min(metrics.pitch_class_entropy, 3.35) / 3.35) * 1.5

    if 1.6 <= metrics.mean_polyphony <= 4.5:
        polyphony_term = 0.5
    elif metrics.mean_polyphony >= 1.2:
        polyphony_term = 0.2
    else:
        polyphony_term = -0.3

    if 1.8 <= metrics.note_density <= 13.0:
        density_term = 0.5
    else:
        density_term = -0.5

    silence_penalty = -1.5 * max(0.0, metrics.silence_ratio - 0.28)

    collapse_penalty = 0.0
    if metrics.repeated_pattern_flag:
        collapse_penalty -= 3.0
    if metrics.silence_loop_flag:
        collapse_penalty -= 3.0
    if metrics.note_count < 32:
        collapse_penalty -= 3.0

    total = (
        eos_term
        + duration_term
        + entropy_term
        + polyphony_term
        + density_term
        + silence_penalty
        + collapse_penalty
    )
    return CandidateScore(
        total=round(total, 4),
        eos_term=round(eos_term, 4),
        duration_term=round(duration_term, 4),
        entropy_term=round(entropy_term, 4),
        polyphony_term=round(polyphony_term, 4),
        density_term=round(density_term, 4),
        silence_penalty=round(silence_penalty, 4),
        collapse_penalty=round(collapse_penalty, 4),
        ended_with_eos=ended_with_eos,
        duration_sec=round(elapsed_sec, 2),
        target_duration_sec=target_duration_sec,
        note_count=metrics.note_count,
        pitch_class_entropy=round(metrics.pitch_class_entropy, 3),
        silence_ratio=round(metrics.silence_ratio, 4),
        mean_polyphony=round(metrics.mean_polyphony, 3),
        repeated_pattern_flag=metrics.repeated_pattern_flag,
        silence_loop_flag=metrics.silence_loop_flag,
    )


@dataclass(frozen=True)
class DPOPreferencePair:
    """Single (chosen, rejected) musical preference pair under identical conditioning."""

    pair_id: str
    style: str
    prompt_midi: str | None
    target_duration_sec: float | None
    prompt_len: int
    chosen_tokens: list[int]
    rejected_tokens: list[int]
    chosen_score: float
    rejected_score: float
    score_margin: float
    chosen_meta: dict[str, Any]
    rejected_meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Return a lightweight human-inspectable summary (without raw token arrays)."""
        return {
            "pair_id": self.pair_id,
            "style": self.style,
            "prompt_midi": self.prompt_midi,
            "target_duration_sec": self.target_duration_sec,
            "prompt_len": self.prompt_len,
            "chosen_len": len(self.chosen_tokens),
            "rejected_len": len(self.rejected_tokens),
            "chosen_score": self.chosen_score,
            "rejected_score": self.rejected_score,
            "score_margin": self.score_margin,
            "chosen_meta": self.chosen_meta,
            "rejected_meta": self.rejected_meta,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DPOPreferencePair:
        return cls(
            pair_id=str(payload["pair_id"]),
            style=str(payload["style"]),
            prompt_midi=(
                str(payload["prompt_midi"]) if payload.get("prompt_midi") is not None else None
            ),
            target_duration_sec=(
                float(payload["target_duration_sec"])
                if payload.get("target_duration_sec") is not None
                else None
            ),
            prompt_len=int(payload["prompt_len"]),
            chosen_tokens=[int(t) for t in payload["chosen_tokens"]],
            rejected_tokens=[int(t) for t in payload["rejected_tokens"]],
            chosen_score=float(payload["chosen_score"]),
            rejected_score=float(payload["rejected_score"]),
            score_margin=float(payload["score_margin"]),
            chosen_meta=dict(payload.get("chosen_meta", {})),
            rejected_meta=dict(payload.get("rejected_meta", {})),
        )


def save_dpo_pairs(
    output_path: str | Path,
    pairs: Sequence[DPOPreferencePair],
    tokenizer_config: TokenizerConfig,
    *,
    metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save preference pairs to a .pt tensor archive and a sidecar .jsonl manifest."""
    pt_path = Path(output_path)
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = pt_path.with_suffix(".jsonl")

    payload = {
        "format": "nocturne_dpo_pairs_v1",
        "tokenizer_config": tokenizer_config.to_dict(),
        "metadata": dict(metadata or {}),
        "pairs": [pair.to_dict() for pair in pairs],
    }
    tmp_pt = pt_path.with_name(pt_path.name + ".tmp")
    torch.save(payload, tmp_pt)
    os.replace(tmp_pt, pt_path)

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair.to_manifest_dict()) + "\n")
    return pt_path, jsonl_path


def load_dpo_pairs(pairs_path: str | Path) -> tuple[list[DPOPreferencePair], TokenizerConfig]:
    """Load preference pairs and their TokenizerConfig from a saved .pt archive."""
    src = Path(pairs_path)
    if not src.is_file():
        raise FileNotFoundError(f"DPO pairs file not found: {src}")
    payload = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "pairs" not in payload:
        raise TypeError(f"Invalid DPO pairs payload in {src}")
    tok_cfg = TokenizerConfig.from_dict(payload["tokenizer_config"])
    pairs = [DPOPreferencePair.from_dict(item) for item in payload["pairs"]]
    return pairs, tok_cfg


def _fit_sequence_to_context(
    tokens: Sequence[int],
    prompt_len: int,
    max_seq_len: int,
    prefix_len: int,
) -> tuple[list[int], int]:
    """Fit a sequence inside ``max_seq_len`` while preserving ``[STYLE(, SECTION)]`` and tail."""
    seq = [int(t) for t in tokens]
    if len(seq) <= max_seq_len:
        return seq, min(prompt_len, len(seq))

    keep_body = max_seq_len - prefix_len
    body_start = len(seq) - keep_body
    fitted = [*seq[:prefix_len], *seq[body_start:]]
    effective_prompt_len = prefix_len + max(0, prompt_len - body_start)
    return fitted, min(effective_prompt_len, len(fitted))


class DPOPairDataset(Dataset[tuple[torch.Tensor, int, torch.Tensor, int]]):
    """Dataset yielding ``(chosen_ids, chosen_prompt_len, rejected_ids, rejected_prompt_len)``."""

    def __init__(
        self,
        pairs: Sequence[DPOPreferencePair],
        *,
        max_seq_len: int,
        prefix_len: int,
    ) -> None:
        if max_seq_len < prefix_len + 2:
            raise ValueError(f"max_seq_len ({max_seq_len}) must be >= {prefix_len + 2}")
        self._items: list[tuple[torch.Tensor, int, torch.Tensor, int]] = []
        for pair in pairs:
            c_seq, c_plen = _fit_sequence_to_context(
                pair.chosen_tokens, pair.prompt_len, max_seq_len, prefix_len
            )
            r_seq, r_plen = _fit_sequence_to_context(
                pair.rejected_tokens, pair.prompt_len, max_seq_len, prefix_len
            )
            self._items.append(
                (
                    torch.tensor(c_seq, dtype=torch.long),
                    c_plen,
                    torch.tensor(r_seq, dtype=torch.long),
                    r_plen,
                )
            )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor, int]:
        return self._items[idx]


def _collate_dpo_batch(
    batch: Sequence[tuple[torch.Tensor, int, torch.Tensor, int]],
    *,
    pad_token_id: int = PAD_TOKEN_ID,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad chosen and rejected sequences dynamically to batch max length."""
    batch_size = len(batch)
    max_chosen = max(item[0].numel() for item in batch)
    max_rejected = max(item[2].numel() for item in batch)

    chosen_ids = torch.full((batch_size, max_chosen), pad_token_id, dtype=torch.long)
    rejected_ids = torch.full((batch_size, max_rejected), pad_token_id, dtype=torch.long)
    chosen_prompt_lens = torch.empty(batch_size, dtype=torch.long)
    rejected_prompt_lens = torch.empty(batch_size, dtype=torch.long)

    for idx, (c_seq, c_plen, r_seq, r_plen) in enumerate(batch):
        chosen_ids[idx, : c_seq.numel()] = c_seq
        rejected_ids[idx, : r_seq.numel()] = r_seq
        chosen_prompt_lens[idx] = c_plen
        rejected_prompt_lens[idx] = r_plen

    return chosen_ids, chosen_prompt_lens, rejected_ids, rejected_prompt_lens


def build_music_completion_mask(
    target_ids: torch.Tensor,
    prompt_lengths: torch.Tensor,
    tokenizer: PianoTokenizer,
) -> torch.Tensor:
    """Return boolean mask ``(B, T-1)`` selecting strictly generated music & EOS targets.

    Masks out prompt prefix positions (``target_pos < prompt_len``), ``PAD``, ``BOS``,
    ``STYLE_*``, ``SECTION_*``, and ``COUNTDOWN_*`` tokens so log-probabilities reflect
    purely model-generated musical decisions and organic ``EOS`` placement.
    """
    seq_len = target_ids.size(1)
    # target_ids[:, t] corresponds to token index (t + 1) in the unshifted sequence.
    target_positions = torch.arange(1, seq_len + 1, device=target_ids.device).unsqueeze(0)
    mask = target_positions >= prompt_lengths.unsqueeze(1)

    mask = mask & (target_ids != tokenizer.pad_id)
    mask = mask & (target_ids != tokenizer.bos_id)
    mask = mask & ~(
        (target_ids >= tokenizer.style_offset) & (target_ids < tokenizer.note_on_offset)
    )
    if tokenizer.has_section_tokens:
        sec_end = tokenizer.section_offset + tokenizer.config.num_sections
        mask = mask & ~((target_ids >= tokenizer.section_offset) & (target_ids < sec_end))
    if tokenizer.has_countdown_tokens:
        cd_end = tokenizer.countdown_offset + tokenizer.config.num_countdowns
        mask = mask & ~((target_ids >= tokenizer.countdown_offset) & (target_ids < cd_end))
    return mask


def compute_sequence_logprobs(
    model: PianoTransformer | DDP,
    sequences: torch.Tensor,
    prompt_lengths: torch.Tensor,
    tokenizer: PianoTokenizer,
    *,
    autocast_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute summed token log-probs and valid token counts over generated music tokens.

    Args:
        model: Policy or frozen reference ``PianoTransformer`` (optionally DDP-wrapped).
        sequences: Padded token sequences of shape ``(B, T)``.
        prompt_lengths: Prompt prefix lengths of shape ``(B,)``.
        tokenizer: Matching ``PianoTokenizer`` defining control token ranges.
        autocast_dtype: Optional AMP dtype for forward pass; log-softmax runs in float32.

    Returns:
        ``(sum_logps, token_counts)`` each of shape ``(B,)`` in float32.
    """
    input_ids = sequences[:, :-1]
    target_ids = sequences[:, 1:]
    mask = build_music_completion_mask(target_ids, prompt_lengths, tokenizer)

    with _autocast_context(sequences.device, autocast_dtype):
        logits, _ = model(input_ids)

    log_probs = F.log_softmax(logits.float(), dim=-1)
    gathered = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    masked_log_probs = gathered * mask.to(dtype=log_probs.dtype)
    sum_logps = masked_log_probs.sum(dim=-1)
    token_counts = mask.sum(dim=-1).to(dtype=log_probs.dtype)
    return sum_logps, token_counts


def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    chosen_token_counts: torch.Tensor,
    *,
    beta: float = 0.1,
    nll_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute pure-PyTorch DPO loss + optional chosen NLL regularizer and reward metrics.

    Implements Rafailov et al. (2023):
      ``L_DPO = -log sigma(beta * ((log pi(y_w) - log pi_ref(y_w)) - (log pi(y_l) - log pi_ref(y_l))))``
    plus an optional length-averaged NLL anchor on chosen sequences:
      ``L = L_DPO + nll_weight * mean(-log pi(y_w) / |y_w|)``.
    """
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0.0, got {beta}")
    if nll_weight < 0.0:
        raise ValueError(f"nll_weight must be >= 0.0, got {nll_weight}")

    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps
    logits = beta * (chosen_logratios - rejected_logratios)
    dpo_loss = -F.logsigmoid(logits).mean()

    safe_counts = chosen_token_counts.clamp(min=1.0)
    nll_loss = -(policy_chosen_logps / safe_counts).mean()
    total_loss = dpo_loss + (nll_weight * nll_loss if nll_weight > 0.0 else 0.0)

    with torch.no_grad():
        chosen_rewards = beta * chosen_logratios
        rejected_rewards = beta * rejected_logratios
        reward_margin = (chosen_rewards - rejected_rewards).mean()
        reward_accuracy = (chosen_rewards > rejected_rewards).float().mean()

    metrics = {
        "total_loss": float(total_loss.detach().item()),
        "dpo_loss": float(dpo_loss.detach().item()),
        "nll_loss": float(nll_loss.detach().item()),
        "chosen_reward": float(chosen_rewards.mean().item()),
        "rejected_reward": float(rejected_rewards.mean().item()),
        "reward_margin": float(reward_margin.item()),
        "reward_accuracy": float(reward_accuracy.item()),
    }
    return total_loss, metrics


@dataclass(frozen=True)
class DPOConfig:
    """Hyperparameters and runtime settings for PianoTransformer DPO alignment."""

    pairs_path: str
    init_from: str
    output_dir: str
    beta: float = 0.1
    nll_weight: float = 0.05
    batch_size: int = 2
    grad_accum_steps: int = 4
    epochs: int = 2
    max_steps: int | None = None
    learning_rate: float = 5e-6
    min_lr: float = 5e-7
    warmup_steps: int = 10
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    gradient_checkpointing: bool = False
    precision: str = "auto"
    val_token_dir: str | None = None
    val_max_batches: int | None = 50
    eval_interval: int = 20
    log_interval: int = 5
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {self.beta}")
        if self.nll_weight < 0.0:
            raise ValueError(f"nll_weight must be >= 0, got {self.nll_weight}")
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be >= 1")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.max_steps is not None and self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1 when set, got {self.max_steps}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.min_lr < 0.0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0, learning_rate={self.learning_rate}]"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError(
                f"precision must be one of auto/fp32/fp16/bf16, got '{self.precision}'"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DPOResult:
    """Summary returned after DPO alignment finishes."""

    final_step: int
    last_dpo_loss: float | None
    last_reward_accuracy: float | None
    last_reward_margin: float | None
    last_val_loss: float | None
    best_inference_checkpoint: Path
    metrics_path: Path
    num_pairs: int


def _get_dpo_lr(step: int, total_steps: int, config: DPOConfig) -> float:
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * float(step + 1) / float(config.warmup_steps)
    if step >= total_steps:
        return config.min_lr
    decay_steps = max(1, total_steps - config.warmup_steps)
    progress = float(step - config.warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + cosine * (config.learning_rate - config.min_lr)


def train_dpo(config: DPOConfig) -> DPOResult:
    """Run pure-PyTorch DPO alignment (single-GPU or native PyTorch DDP)."""
    dist_ctx, device, owns_process_group = _init_distributed(config.device)
    try:
        return _train_dpo_loop(config, dist_ctx=dist_ctx, device=device)
    finally:
        if owns_process_group and dist.is_initialized():
            dist.destroy_process_group()


def _train_dpo_loop(
    config: DPOConfig,
    *,
    dist_ctx: Any,
    device: torch.device,
) -> DPOResult:
    autocast_dtype, use_scaler = resolve_precision(config.precision, device)
    _seed_everything(config.seed + dist_ctx.rank)

    output_dir = Path(config.output_dir)
    if dist_ctx.is_master:
        output_dir.mkdir(parents=True, exist_ok=True)
    if dist_ctx.enabled:
        dist.barrier()

    metrics_path = output_dir / "metrics.jsonl"
    best_inference_path = output_dir / "best_inference.pt"

    pairs, pairs_tok_cfg = load_dpo_pairs(config.pairs_path)
    if not pairs:
        raise ValueError(f"DPO pairs archive {config.pairs_path} is empty")

    init_ckpt = load_checkpoint(config.init_from, map_location="cpu")
    for required_key in ("model_config", "model_state_dict"):
        if required_key not in init_ckpt:
            raise KeyError(
                f"Init checkpoint {config.init_from} is missing required key '{required_key}'"
            )

    ckpt_model_cfg = ModelConfig.from_dict(init_ckpt["model_config"])
    ckpt_tok_cfg = (
        TokenizerConfig.from_dict(init_ckpt["tokenizer_config"])
        if init_ckpt.get("tokenizer_config") is not None
        else TokenizerConfig()
    )
    if ckpt_tok_cfg != pairs_tok_cfg:
        raise ValueError(
            "DPO pairs tokenizer_config does not match init checkpoint tokenizer_config"
        )
    tokenizer = PianoTokenizer(ckpt_tok_cfg)
    if tokenizer.vocab_size != ckpt_model_cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"model vocab_size ({ckpt_model_cfg.vocab_size})"
        )

    # Disable dropout on policy during DPO so log pi - log pi_ref is an unbiased KL estimate.
    policy_cfg = replace(
        ckpt_model_cfg,
        dropout=0.0,
        gradient_checkpointing=config.gradient_checkpointing,
    )
    ref_cfg = replace(ckpt_model_cfg, dropout=0.0, gradient_checkpointing=False)

    fp32_state = _upcast_state_dict_to_fp32(init_ckpt["model_state_dict"])
    raw_policy = PianoTransformer(policy_cfg).to(device)
    raw_policy.load_state_dict(fp32_state)

    ref_model = PianoTransformer(ref_cfg).to(device)
    ref_model.load_state_dict(fp32_state)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad_(False)

    optimizer = raw_policy.configure_optimizers(
        weight_decay=config.weight_decay,
        learning_rate=config.learning_rate,
        betas=(config.beta1, config.beta2),
        device_type=device.type,
    )
    scaler = _create_grad_scaler(device.type, enabled=use_scaler)

    policy: PianoTransformer | DDP = (
        DDP(
            raw_policy,
            device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None,
            output_device=dist_ctx.local_rank if device.type == "cuda" else None,
            # PianoTransformer only registers immutable RoPE cos/sin buffers; disabling
            # per-forward in-place buffer broadcast allows two forwards (chosen + rejected)
            # per backward step under gradient checkpointing without version-counter conflicts.
            broadcast_buffers=False,
        )
        if dist_ctx.enabled
        else raw_policy
    )

    prefix_len = 2 if tokenizer.has_section_tokens else 1
    dataset = DPOPairDataset(
        pairs,
        max_seq_len=policy_cfg.max_seq_len,
        prefix_len=prefix_len,
    )
    sampler: DistributedSampler[Any] | None = (
        DistributedSampler(
            dataset,
            num_replicas=dist_ctx.world_size,
            rank=dist_ctx.rank,
            shuffle=True,
            seed=config.seed,
        )
        if dist_ctx.enabled
        else None
    )
    loader_gen = torch.Generator()
    loader_gen.manual_seed(config.seed + dist_ctx.rank)
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=False,
        collate_fn=lambda batch: _collate_dpo_batch(batch, pad_token_id=tokenizer.pad_id),
        generator=loader_gen if sampler is None else None,
    )

    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] | None = None
    if config.val_token_dir is not None:
        val_dataset = PianoSequenceDataset(
            token_dir=config.val_token_dir,
            split="validation",
            context_length=policy_cfg.max_seq_len,
            stride=None,
            use_section_tokens=tokenizer.has_section_tokens,
            use_countdown_tokens=tokenizer.has_countdown_tokens,
        )
        val_sampler: DistributedSampler[Any] | None = (
            DistributedSampler(
                val_dataset,
                num_replicas=dist_ctx.world_size,
                rank=dist_ctx.rank,
                shuffle=False,
            )
            if dist_ctx.enabled
            else None
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=max(1, config.batch_size * 2),
            shuffle=False,
            sampler=val_sampler,
            num_workers=0,
        )

    micro_per_epoch = max(1, len(loader))
    steps_per_epoch = max(1, math.ceil(micro_per_epoch / config.grad_accum_steps))
    total_steps = (
        config.max_steps if config.max_steps is not None else steps_per_epoch * config.epochs
    )

    if dist_ctx.is_master:
        precision_label = str(autocast_dtype).replace("torch.", "") if autocast_dtype else "fp32"
        ddp_label = f", ddp_world={dist_ctx.world_size}" if dist_ctx.enabled else ""
        print(
            f"DPO alignment on {device} | pairs={len(dataset)} | "
            f"beta={config.beta}, nll_weight={config.nll_weight}, lr={config.learning_rate:.1e} | "
            f"batch={config.batch_size}x{config.grad_accum_steps}"
            f"{f'x{dist_ctx.world_size}' if dist_ctx.enabled else ''} | "
            f"steps=0->{total_steps} [precision={precision_label}, "
            f"grad_ckpt={config.gradient_checkpointing}{ddp_label}]",
            flush=True,
        )

    last_val_loss: float | None = None
    if val_loader is not None:
        init_eval = evaluate(
            policy, val_loader, device, autocast_dtype, max_batches=config.val_max_batches
        )
        last_val_loss = init_eval["val_loss"]
        if dist_ctx.is_master:
            print(
                f"[eval] step=    0 | val_loss={init_eval['val_loss']:.4f} | "
                f"val_ppl={init_eval['val_ppl']:.2f}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "event": "eval",
                            "step": 0,
                            "val_loss": init_eval["val_loss"],
                            "val_ppl": init_eval["val_ppl"],
                        }
                    )
                    + "\n"
                )

    def _batch_iter() -> Any:
        epoch = 0
        while True:
            if sampler is not None:
                sampler.set_epoch(epoch)
            yield from loader
            epoch += 1

    batches = _batch_iter()
    raw_policy.train()
    last_dpo_loss: float | None = None
    last_reward_acc: float | None = None
    last_reward_margin: float | None = None
    step_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        lr = _get_dpo_lr(step - 1, total_steps, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_metrics = {
            "total_loss": 0.0,
            "dpo_loss": 0.0,
            "nll_loss": 0.0,
            "chosen_reward": 0.0,
            "rejected_reward": 0.0,
            "reward_margin": 0.0,
            "reward_accuracy": 0.0,
        }

        for micro_idx in range(config.grad_accum_steps):
            chosen_ids, chosen_plens, rejected_ids, rejected_plens = next(batches)
            chosen_ids = chosen_ids.to(device, non_blocking=device.type == "cuda")
            chosen_plens = chosen_plens.to(device, non_blocking=device.type == "cuda")
            rejected_ids = rejected_ids.to(device, non_blocking=device.type == "cuda")
            rejected_plens = rejected_plens.to(device, non_blocking=device.type == "cuda")

            sync_ctx = (
                policy.no_sync()
                if (isinstance(policy, DDP) and micro_idx < config.grad_accum_steps - 1)
                else contextlib.nullcontext()
            )
            with sync_ctx:
                pol_c_logps, c_counts = compute_sequence_logprobs(
                    policy, chosen_ids, chosen_plens, tokenizer, autocast_dtype=autocast_dtype
                )
                pol_r_logps, _ = compute_sequence_logprobs(
                    policy, rejected_ids, rejected_plens, tokenizer, autocast_dtype=autocast_dtype
                )
                with torch.no_grad():
                    ref_c_logps, _ = compute_sequence_logprobs(
                        ref_model,
                        chosen_ids,
                        chosen_plens,
                        tokenizer,
                        autocast_dtype=autocast_dtype,
                    )
                    ref_r_logps, _ = compute_sequence_logprobs(
                        ref_model,
                        rejected_ids,
                        rejected_plens,
                        tokenizer,
                        autocast_dtype=autocast_dtype,
                    )

                loss, micro_m = compute_dpo_loss(
                    pol_c_logps,
                    pol_r_logps,
                    ref_c_logps,
                    ref_r_logps,
                    c_counts,
                    beta=config.beta,
                    nll_weight=config.nll_weight,
                )
                scaled_loss = loss / float(config.grad_accum_steps)
                scaler.scale(scaled_loss).backward()

            for k in accum_metrics:
                accum_metrics[k] += micro_m[k] / float(config.grad_accum_steps)

        scaler.unscale_(optimizer)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                raw_policy.parameters(),
                config.grad_clip if config.grad_clip > 0.0 else float("inf"),
            ).item()
        )
        scaler.step(optimizer)
        scaler.update()

        if dist_ctx.enabled:
            keys = list(accum_metrics.keys())
            vec = torch.tensor(
                [accum_metrics[k] for k in keys], dtype=torch.float64, device=device
            )
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            vec /= float(dist_ctx.world_size)
            for idx, k in enumerate(keys):
                accum_metrics[k] = float(vec[idx].item())

        last_dpo_loss = accum_metrics["dpo_loss"]
        last_reward_acc = accum_metrics["reward_accuracy"]
        last_reward_margin = accum_metrics["reward_margin"]

        should_log = step == 1 or step % config.log_interval == 0 or step == total_steps
        if should_log and dist_ctx.is_master:
            dt = time.perf_counter() - step_start
            print(
                f"step={step:4d}/{total_steps} | loss={accum_metrics['total_loss']:.4f} "
                f"(dpo={accum_metrics['dpo_loss']:.4f}, nll={accum_metrics['nll_loss']:.4f}) | "
                f"acc={accum_metrics['reward_accuracy'] * 100:5.1f}% "
                f"margin={accum_metrics['reward_margin']:+.3f} | "
                f"lr={lr:.2e} | grad_norm={grad_norm:.2f} | dt={dt:.2f}s",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "event": "train",
                            "step": step,
                            "lr": lr,
                            "grad_norm": grad_norm,
                            **accum_metrics,
                        }
                    )
                    + "\n"
                )
            step_start = time.perf_counter()

        should_eval = val_loader is not None and (
            step % config.eval_interval == 0 or step == total_steps
        )
        if should_eval:
            assert val_loader is not None
            ev = evaluate(
                policy, val_loader, device, autocast_dtype, max_batches=config.val_max_batches
            )
            last_val_loss = ev["val_loss"]
            if dist_ctx.is_master:
                print(
                    f"[eval] step={step:4d} | val_loss={ev['val_loss']:.4f} | "
                    f"val_ppl={ev['val_ppl']:.2f}",
                    flush=True,
                )
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "event": "eval",
                                "step": step,
                                "val_loss": ev["val_loss"],
                                "val_ppl": ev["val_ppl"],
                            }
                        )
                        + "\n"
                    )

    if dist_ctx.is_master:
        save_inference_checkpoint(
            best_inference_path,
            model=raw_policy,
            step=total_steps,
            best_val_loss=last_val_loss if last_val_loss is not None else float("inf"),
            tokenizer_config=ckpt_tok_cfg,
            dtype=torch.float16,
        )
    if dist_ctx.enabled:
        dist.barrier()

    return DPOResult(
        final_step=total_steps,
        last_dpo_loss=last_dpo_loss,
        last_reward_accuracy=last_reward_acc,
        last_reward_margin=last_reward_margin,
        last_val_loss=last_val_loss,
        best_inference_checkpoint=best_inference_path,
        metrics_path=metrics_path,
        num_pairs=len(dataset),
    )

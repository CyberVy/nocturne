"""Self-contained PyTorch mixed-precision training loop with atomic checkpoint resume."""

from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nocturne.data.dataset import (
    LengthBucket,
    LengthBucketBatchSampler,
    LengthBucketCollator,
    PianoSequenceDataset,
    parse_length_buckets,
)
from nocturne.generate import resolve_device
from nocturne.model import ModelConfig, PianoTransformer
from nocturne.tokenizer import PROFILE_GROUP_ORDER, PianoTokenizer, TokenizerConfig


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and runtime settings for PianoTransformer pretraining."""

    token_dir: str
    output_dir: str
    model_preset: str = "base"
    context_length: int = 2048
    rope_theta: float | None = None
    stride: int | None = None
    pitch_shift_range: int = 6
    time_stretch_range: float = 0.05
    style_dropout_prob: float = 0.15
    length_dropout_prob: float = 0.15
    profile_dropout_prob: float = 0.25
    all_profile_dropout_prob: float = 0.10
    gradient_checkpointing: bool = False
    random_crop: bool = False
    bos_sample_prob: float = 0.0
    eos_sample_prob: float = 0.15
    piece_sampling: str = "chunk"
    composer_sampling: str = "natural"
    max_uncond_style_share: float = 0.25
    max_piece_tokens: int | None = None
    use_length_tokens: bool = True
    use_profile_tokens: bool = False
    auto_resume: bool = False
    batch_size: int = 16
    length_buckets: str | None = None
    bucket_warmup: bool = True
    grad_accum_steps: int = 4
    max_steps: int = 3000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    new_token_lr_mult: float = 1.0
    new_token_start_id: int | None = None
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    precision: str = "auto"
    eval_interval: int = 200
    eval_max_batches: int | None = 50
    log_interval: int = 20
    save_interval: int = 200
    num_workers: int = 2
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.use_profile_tokens and not self.use_length_tokens:
            raise ValueError("use_profile_tokens=True requires use_length_tokens=True")
        min_ctx = (
            1
            + int(self.use_length_tokens)
            + (len(PROFILE_GROUP_ORDER) if self.use_profile_tokens else 0)
        )
        if self.context_length < min_ctx:
            raise ValueError(f"context_length must be >= {min_ctx}, got {self.context_length}")
        if self.rope_theta is not None and self.rope_theta <= 0.0:
            raise ValueError(f"rope_theta must be > 0.0 when set, got {self.rope_theta}")
        if self.piece_sampling not in ("chunk", "balanced"):
            raise ValueError(
                f"piece_sampling must be 'chunk' or 'balanced', got '{self.piece_sampling}'"
            )
        if self.composer_sampling not in ("natural", "balanced"):
            raise ValueError(
                f"composer_sampling must be 'natural' or 'balanced', got '{self.composer_sampling}'"
            )
        if not (0.0 < self.max_uncond_style_share <= 1.0):
            raise ValueError(
                f"max_uncond_style_share must be in (0.0, 1.0], got {self.max_uncond_style_share}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.length_buckets is not None:
            parsed_buckets = parse_length_buckets(self.length_buckets)
            if parsed_buckets[0].length < min_ctx:
                raise ValueError(
                    f"Smallest bucket length ({parsed_buckets[0].length}) must be >= {min_ctx}"
                )
            if parsed_buckets[-1].length > self.context_length:
                raise ValueError(
                    f"Largest bucket length ({parsed_buckets[-1].length}) exceeds "
                    f"context_length ({self.context_length})"
                )
        if self.grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {self.grad_accum_steps}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.min_lr < 0.0 or self.min_lr > self.learning_rate:
            raise ValueError(
                f"min_lr ({self.min_lr}) must be in [0, learning_rate={self.learning_rate}]"
            )
        if self.new_token_lr_mult <= 0.0:
            raise ValueError(
                f"new_token_lr_mult must be > 0, got {self.new_token_lr_mult}"
            )
        if self.new_token_start_id is not None and self.new_token_start_id < 0:
            raise ValueError(
                f"new_token_start_id must be >= 0 when set, got {self.new_token_start_id}"
            )
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.grad_clip < 0.0:
            raise ValueError(f"grad_clip must be >= 0, got {self.grad_clip}")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError(
                f"precision must be one of auto/fp32/fp16/bf16, got '{self.precision}'"
            )
        if self.eval_interval < 1 or self.log_interval < 1 or self.save_interval < 1:
            raise ValueError("eval_interval, log_interval, and save_interval must be >= 1")
        if self.eval_max_batches is not None and self.eval_max_batches < 1:
            raise ValueError(f"eval_max_batches must be >= 1, got {self.eval_max_batches}")
        if not (0.0 <= self.bos_sample_prob <= 1.0):
            raise ValueError(f"bos_sample_prob must be in [0.0, 1.0], got {self.bos_sample_prob}")
        if not (0.0 <= self.eos_sample_prob <= 1.0):
            raise ValueError(f"eos_sample_prob must be in [0.0, 1.0], got {self.eos_sample_prob}")
        if self.bos_sample_prob + self.eos_sample_prob > 1.0:
            raise ValueError(
                f"bos_sample_prob ({self.bos_sample_prob}) + eos_sample_prob "
                f"({self.eos_sample_prob}) must be <= 1.0"
            )
        if self.max_piece_tokens is not None and self.max_piece_tokens < 1:
            raise ValueError(
                f"max_piece_tokens must be >= 1 when set, got {self.max_piece_tokens}"
            )
        if self.pitch_shift_range < 0:
            raise ValueError(f"pitch_shift_range must be >= 0, got {self.pitch_shift_range}")
        if not (0.0 <= self.time_stretch_range < 0.5):
            raise ValueError(
                f"time_stretch_range must be in [0.0, 0.5), got {self.time_stretch_range}"
            )
        if not (0.0 <= self.style_dropout_prob <= 1.0):
            raise ValueError(
                f"style_dropout_prob must be in [0.0, 1.0], got {self.style_dropout_prob}"
            )
        if not (0.0 <= self.length_dropout_prob <= 1.0):
            raise ValueError(
                f"length_dropout_prob must be in [0.0, 1.0], got {self.length_dropout_prob}"
            )
        if not (0.0 <= self.profile_dropout_prob <= 1.0):
            raise ValueError(
                f"profile_dropout_prob must be in [0.0, 1.0], got {self.profile_dropout_prob}"
            )
        if not (0.0 <= self.all_profile_dropout_prob <= 1.0):
            raise ValueError(
                f"all_profile_dropout_prob must be in [0.0, 1.0], "
                f"got {self.all_profile_dropout_prob}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TrainConfig:
        return cls(**payload)


@dataclass(frozen=True)
class TrainResult:
    """Summary returned after training finishes."""

    final_step: int
    best_val_loss: float
    last_train_loss: float | None
    last_val_loss: float | None
    latest_checkpoint: Path
    best_checkpoint: Path | None
    metrics_path: Path
    param_count: int
    best_inference_checkpoint: Path | None = None


def get_lr(step: int, config: TrainConfig) -> float:
    """Compute learning rate with linear warmup followed by cosine decay."""
    if config.warmup_steps > 0 and step < config.warmup_steps:
        return config.learning_rate * float(step + 1) / float(config.warmup_steps)
    if step >= config.max_steps:
        return config.min_lr

    decay_steps = max(1, config.max_steps - config.warmup_steps)
    progress = float(step - config.warmup_steps) / float(decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.min_lr + cosine * (config.learning_rate - config.min_lr)


def _has_native_cuda_bf16() -> bool:
    """Return True only when the active CUDA GPU supports hardware (non-emulated) BF16."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_precision(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Resolve autocast dtype and whether GradScaler should be enabled."""
    if device.type == "cuda":
        if precision == "auto":
            if _has_native_cuda_bf16():
                return torch.bfloat16, False
            return torch.float16, True
        if precision == "bf16":
            return torch.bfloat16, False
        if precision == "fp16":
            return torch.float16, True
        return None, False

    if precision in ("auto", "fp32"):
        return None, False
    if precision == "bf16":
        return torch.bfloat16, False
    raise ValueError(f"Precision '{precision}' is only supported on CUDA devices")


def _create_grad_scaler(device_type: str, enabled: bool) -> Any:
    amp_scaler = getattr(torch.amp, "GradScaler", None)
    if amp_scaler is not None:
        return amp_scaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class _GracefulSignalGuard:
    """Capture SIGUSR1 (save & continue) and SIGTERM/SIGINT (save & exit)."""

    def __init__(self) -> None:
        self.save_requested = False
        self.stop_requested = False
        self.last_signal_name: str | None = None
        self._prev_handlers: dict[int, Any] = {}
        self._active = threading.current_thread() is threading.main_thread()

    def _handle_save_only(self, signum: int, _frame: Any) -> None:
        self.save_requested = True
        self.last_signal_name = signal.Signals(signum).name

    def _handle_save_and_stop(self, signum: int, _frame: Any) -> None:
        if self.stop_requested and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.save_requested = True
        self.stop_requested = True
        self.last_signal_name = signal.Signals(signum).name

    def clear_save(self) -> None:
        self.save_requested = False

    def __enter__(self) -> _GracefulSignalGuard:
        if not self._active:
            return self
        for sig in (signal.SIGTERM, signal.SIGINT):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_save_and_stop)
        if hasattr(signal, "SIGUSR1"):
            sig_usr1 = signal.SIGUSR1
            self._prev_handlers[sig_usr1] = signal.getsignal(sig_usr1)
            signal.signal(sig_usr1, self._handle_save_only)
        return self

    def __exit__(self, *_exc: Any) -> None:
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()


def _autocast_context(device: torch.device, dtype: torch.dtype | None) -> Any:
    if dtype is None:
        return contextlib.nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def save_checkpoint(
    path: str | Path,
    *,
    model: PianoTransformer,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    step: int,
    best_val_loss: float,
    tokenizer_config: TokenizerConfig,
    train_config: TrainConfig,
) -> Path:
    """Atomically save a full training checkpoint (model, optimizer, scaler, configs)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "model_config": model.config.to_dict(),
        "tokenizer_config": tokenizer_config.to_dict(),
        "train_config": train_config.to_dict(),
    }

    tmp_path = dest.with_name(dest.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, dest)
    return dest


def _convert_state_dict_for_inference(
    state_dict: dict[str, torch.Tensor],
    dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    if not dtype.is_floating_point:
        raise ValueError(f"Inference checkpoint dtype must be floating-point, got {dtype}")
    compact_state_dict: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if tensor.is_floating_point():
            compact_state_dict[key] = tensor.detach().to(device="cpu", dtype=dtype)
        else:
            compact_state_dict[key] = tensor.detach().to(device="cpu")
    return compact_state_dict


def _write_inference_checkpoint(
    path: str | Path,
    *,
    state_dict: dict[str, torch.Tensor],
    model_config: ModelConfig,
    tokenizer_config: TokenizerConfig,
    step: int,
    best_val_loss: float,
    dtype: torch.dtype,
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "checkpoint_type": "inference",
        "weights_dtype": str(dtype).replace("torch.", ""),
        "model_state_dict": _convert_state_dict_for_inference(state_dict, dtype),
        "model_config": model_config.to_dict(),
        "tokenizer_config": tokenizer_config.to_dict(),
        "step": int(step),
        "best_val_loss": float(best_val_loss),
    }

    tmp_path = dest.with_name(dest.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, dest)
    return dest


def save_inference_checkpoint(
    path: str | Path,
    *,
    model: PianoTransformer,
    step: int,
    best_val_loss: float,
    tokenizer_config: TokenizerConfig,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Atomically save a compact weights-only checkpoint for generation/inference."""
    return _write_inference_checkpoint(
        path,
        state_dict=model.state_dict(),
        model_config=model.config,
        tokenizer_config=tokenizer_config,
        step=step,
        best_val_loss=best_val_loss,
        dtype=dtype,
    )


def export_inference_checkpoint(
    source_path: str | Path,
    output_path: str | Path,
    *,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Convert a full training checkpoint into a compact weights-only inference checkpoint."""
    checkpoint = load_checkpoint(source_path, map_location="cpu")
    for required_key in ("model_state_dict", "model_config"):
        if required_key not in checkpoint:
            raise KeyError(
                f"Source checkpoint {source_path} is missing required key '{required_key}'"
            )

    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    raw_tokenizer_config = checkpoint.get("tokenizer_config")
    tokenizer_config = (
        TokenizerConfig.from_dict(raw_tokenizer_config)
        if raw_tokenizer_config is not None
        else TokenizerConfig()
    )
    return _write_inference_checkpoint(
        output_path,
        state_dict=checkpoint["model_state_dict"],
        model_config=model_config,
        tokenizer_config=tokenizer_config,
        step=int(checkpoint.get("step", 0)),
        best_val_loss=float(checkpoint.get("best_val_loss", float("inf"))),
        dtype=dtype,
    )


def load_checkpoint(path: str | Path, map_location: str | torch.device) -> dict[str, Any]:
    """Load a serialized training checkpoint dictionary from disk."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected dict checkpoint in {ckpt_path}, got {type(checkpoint).__name__}")
    return checkpoint


@dataclass(frozen=True)
class _DistContext:
    """Process-group metadata for native PyTorch DDP (WORLD_SIZE > 1)."""

    enabled: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def _init_distributed(device_arg: str) -> tuple[_DistContext, torch.device, bool]:
    """Initialize torch.distributed when launched under torchrun (WORLD_SIZE > 1)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return _DistContext(), resolve_device(device_arg), False

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if device_arg in ("auto", "cuda") and torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        backend = "nccl"
    else:
        device = resolve_device(device_arg)
        backend = "gloo"

    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group(backend=backend)

    return (
        _DistContext(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size),
        device,
        owns_process_group,
    )


def _upcast_state_dict_to_fp32(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Upcast floating-point tensors (e.g. FP16 inference weights) to FP32 for training."""
    return {
        key: (tensor.float() if tensor.is_floating_point() else tensor)
        for key, tensor in state_dict.items()
    }


def _load_warm_start_state_dict(
    model: PianoTransformer,
    source_state_dict: dict[str, torch.Tensor],
    *,
    old_vocab_size: int,
    new_vocab_size: int,
    new_row_init_std: float = 0.02,
) -> None:
    """Load FP32-upcast warm-start weights, independently initializing added vocab rows.

    Rows ``0..old_vocab_size - 1`` are copied verbatim. New rows ``old_vocab_size..`` are
    sampled independently from ``N(0, new_row_init_std^2)`` (matching scratch embedding init)
    so added control tokens start nearly orthogonal to each other and to pretrained hidden
    states rather than clustering on a single existing token.
    """
    fp32_state = _upcast_state_dict_to_fp32(source_state_dict)
    if old_vocab_size == new_vocab_size:
        model.load_state_dict(fp32_state)
        return
    if old_vocab_size > new_vocab_size:
        raise ValueError(
            f"Cannot shrink vocab_size on warm-start ({old_vocab_size} -> {new_vocab_size})"
        )
    if new_row_init_std < 0.0:
        raise ValueError(f"new_row_init_std must be >= 0.0, got {new_row_init_std}")

    src_emb = fp32_state["token_embedding.weight"]
    if src_emb.shape != (old_vocab_size, model.config.d_model):
        raise ValueError(
            f"Unexpected source token_embedding.weight shape {tuple(src_emb.shape)}; "
            f"expected ({old_vocab_size}, {model.config.d_model})"
        )

    extended_emb = torch.empty(
        (new_vocab_size, model.config.d_model),
        dtype=torch.float32,
        device=src_emb.device,
    )
    extended_emb[:old_vocab_size].copy_(src_emb)
    torch.nn.init.normal_(extended_emb[old_vocab_size:], mean=0.0, std=new_row_init_std)

    merged_state = dict(fp32_state)
    merged_state["token_embedding.weight"] = extended_emb
    if "lm_head.weight" in merged_state:
        merged_state["lm_head.weight"] = extended_emb

    model.load_state_dict(merged_state)
    # Re-assert weight tying between token_embedding and lm_head.
    model.lm_head.weight = model.token_embedding.weight


def evaluate(
    model: PianoTransformer | DDP,
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Compute token-weighted validation cross-entropy loss and perplexity."""
    raw_model = model.module if isinstance(model, DDP) else model
    was_training = raw_model.training
    raw_model.eval()
    pad_id = raw_model.config.pad_token_id

    total_loss = 0.0
    total_tokens = 0
    batches_evaluated = 0

    with torch.no_grad():
        for input_ids, target_ids in val_loader:
            input_ids = input_ids.to(device, non_blocking=device.type == "cuda")
            target_ids = target_ids.to(device, non_blocking=device.type == "cuda")

            valid_tokens = int((target_ids != pad_id).sum().item())
            if valid_tokens == 0:
                continue

            with _autocast_context(device, autocast_dtype):
                _, loss = raw_model(input_ids, targets=target_ids)
            assert loss is not None

            total_loss += float(loss.item()) * valid_tokens
            total_tokens += valid_tokens
            batches_evaluated += 1

            if max_batches is not None and batches_evaluated >= max_batches:
                break

    if dist.is_available() and dist.is_initialized():
        stats = torch.tensor([total_loss, float(total_tokens)], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss = float(stats[0].item())
        total_tokens = int(stats[1].item())

    if was_training:
        raw_model.train()

    if total_tokens == 0:
        return {"val_loss": float("inf"), "val_ppl": float("inf"), "val_tokens": 0.0}

    mean_loss = total_loss / total_tokens
    return {
        "val_loss": mean_loss,
        "val_ppl": math.exp(min(mean_loss, 20.0)),
        "val_tokens": float(total_tokens),
    }


def _cycle_batches(
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    sampler: DistributedSampler[Any] | LengthBucketBatchSampler | None = None,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    epoch = 0
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        yield from loader
        epoch += 1


def _warmup_bucket_allocator(
    model: PianoTransformer,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    *,
    max_bucket: LengthBucket,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> None:
    """Run one dummy max-bucket forward+backward to pre-reserve CUDA allocator blocks."""
    non_pad_id = 1 if model.config.pad_token_id == 0 else 0
    dummy_input = torch.full(
        (max_bucket.batch_size, max_bucket.length),
        non_pad_id,
        dtype=torch.long,
        device=device,
    )
    dummy_target = torch.full(
        (max_bucket.batch_size, max_bucket.length),
        non_pad_id,
        dtype=torch.long,
        device=device,
    )
    was_training = model.training
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with _autocast_context(device, autocast_dtype):
        _, dummy_loss = model(dummy_input, targets=dummy_target)
        assert dummy_loss is not None
    scaler.scale(dummy_loss).backward()
    optimizer.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()


def _append_metric(metrics_path: Path, record: dict[str, Any]) -> None:
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    train_config: TrainConfig,
    *,
    model_config: ModelConfig | None = None,
    resume_from: str | Path | None = None,
    init_from: str | Path | None = None,
    dropout_override: float | None = None,
) -> TrainResult:
    """Run mixed-precision causal LM training with optional PyTorch DDP and atomic checkpoints."""
    if resume_from is not None and init_from is not None:
        raise ValueError("resume_from and init_from are mutually exclusive")

    dist_ctx, device, owns_process_group = _init_distributed(train_config.device)
    try:
        return _train_loop(
            train_config,
            dist_ctx=dist_ctx,
            device=device,
            model_config=model_config,
            resume_from=resume_from,
            init_from=init_from,
            dropout_override=dropout_override,
        )
    finally:
        if owns_process_group and dist.is_initialized():
            dist.destroy_process_group()


def _train_loop(
    train_config: TrainConfig,
    *,
    dist_ctx: _DistContext,
    device: torch.device,
    model_config: ModelConfig | None = None,
    resume_from: str | Path | None = None,
    init_from: str | Path | None = None,
    dropout_override: float | None = None,
) -> TrainResult:
    autocast_dtype, use_scaler = resolve_precision(train_config.precision, device)
    _seed_everything(train_config.seed + dist_ctx.rank)

    output_dir = Path(train_config.output_dir)
    if dist_ctx.is_master:
        output_dir.mkdir(parents=True, exist_ok=True)
    if dist_ctx.enabled:
        dist.barrier()

    metrics_path = output_dir / "metrics.jsonl"
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    best_inference_path = output_dir / "best_inference.pt"

    effective_resume_from = resume_from
    if effective_resume_from is None and train_config.auto_resume and latest_path.is_file():
        effective_resume_from = latest_path
        if dist_ctx.is_master:
            print(f"Auto-resuming from existing checkpoint: {latest_path}", flush=True)
    effective_init_from = None if effective_resume_from is not None else init_from

    parsed_buckets = (
        parse_length_buckets(train_config.length_buckets)
        if train_config.length_buckets is not None
        else None
    )

    # With num_workers > 0, let DataLoader seed each worker's PyTorch RNG uniquely from
    # loader_generator so workers do not duplicate random crops or pitch transpositions.
    dataset_seed = (
        train_config.seed + dist_ctx.rank if train_config.num_workers == 0 else None
    )
    train_dataset = PianoSequenceDataset(
        token_dir=train_config.token_dir,
        split="train",
        context_length=train_config.context_length,
        stride=train_config.stride,
        pitch_shift_range=train_config.pitch_shift_range,
        time_stretch_range=train_config.time_stretch_range,
        style_dropout_prob=train_config.style_dropout_prob,
        length_dropout_prob=train_config.length_dropout_prob,
        profile_dropout_prob=train_config.profile_dropout_prob,
        all_profile_dropout_prob=train_config.all_profile_dropout_prob,
        seed=dataset_seed,
        random_crop=train_config.random_crop,
        bos_sample_prob=train_config.bos_sample_prob,
        eos_sample_prob=train_config.eos_sample_prob,
        piece_sampling=train_config.piece_sampling,
        composer_sampling=train_config.composer_sampling,
        max_uncond_style_share=train_config.max_uncond_style_share,
        max_piece_tokens=train_config.max_piece_tokens,
        use_length_tokens=train_config.use_length_tokens,
        use_profile_tokens=train_config.use_profile_tokens,
        pad_to_context_length=parsed_buckets is None,
    )
    val_dataset = PianoSequenceDataset(
        token_dir=train_config.token_dir,
        split="validation",
        context_length=train_config.context_length,
        stride=None,
        pitch_shift_range=0,
        time_stretch_range=0.0,
        style_dropout_prob=0.0,
        length_dropout_prob=0.0,
        profile_dropout_prob=0.0,
        all_profile_dropout_prob=0.0,
        eos_sample_prob=0.0,
        use_length_tokens=train_config.use_length_tokens,
        use_profile_tokens=train_config.use_profile_tokens,
    )
    if len(train_dataset) == 0:
        raise ValueError(f"Training dataset at {train_config.token_dir} produced 0 chunks")

    tokenizer_config = train_dataset.tokenizer_config
    vocab_size = train_dataset.vocab_size

    resume_checkpoint: dict[str, Any] | None = None
    init_checkpoint: dict[str, Any] | None = None
    init_old_vocab_size: int | None = None
    init_old_max_seq_len: int | None = None
    init_old_rope_theta: float | None = None
    if effective_resume_from is not None:
        resume_checkpoint = load_checkpoint(effective_resume_from, map_location=device)
        ckpt_tok_cfg = TokenizerConfig.from_dict(resume_checkpoint["tokenizer_config"])
        if ckpt_tok_cfg != tokenizer_config:
            raise ValueError("Checkpoint tokenizer_config does not match dataset tokenizer_config")
        ckpt_model_cfg = ModelConfig.from_dict(resume_checkpoint["model_config"])
        if model_config is not None and replace(
            model_config, gradient_checkpointing=False
        ) != replace(ckpt_model_cfg, gradient_checkpointing=False):
            raise ValueError("Explicit model_config does not match checkpoint model_config")
        resolved_model_config = replace(
            ckpt_model_cfg,
            gradient_checkpointing=train_config.gradient_checkpointing,
        )
    elif effective_init_from is not None:
        init_checkpoint = load_checkpoint(effective_init_from, map_location="cpu")
        if "model_state_dict" not in init_checkpoint or "model_config" not in init_checkpoint:
            raise KeyError(
                f"Init checkpoint {effective_init_from} is missing "
                "'model_state_dict' or 'model_config'"
            )
        ckpt_model_cfg = ModelConfig.from_dict(init_checkpoint["model_config"])
        init_old_vocab_size = ckpt_model_cfg.vocab_size
        init_old_max_seq_len = ckpt_model_cfg.max_seq_len
        init_old_rope_theta = ckpt_model_cfg.rope_theta
        if init_checkpoint.get("tokenizer_config") is not None:
            ckpt_tok_cfg = TokenizerConfig.from_dict(init_checkpoint["tokenizer_config"])
            old_tok = PianoTokenizer(ckpt_tok_cfg)
            new_tok = PianoTokenizer(tokenizer_config)
            if (
                replace(
                    ckpt_tok_cfg,
                    include_length_tokens=tokenizer_config.include_length_tokens,
                    include_profile_tokens=tokenizer_config.include_profile_tokens,
                )
                != tokenizer_config
            ):
                raise ValueError(
                    "Init checkpoint tokenizer_config is incompatible with target tokenizer_config"
                )
            if old_tok.vocab_size > new_tok.vocab_size:
                raise ValueError(
                    f"Init checkpoint vocab_size ({old_tok.vocab_size}) exceeds "
                    f"target vocab_size ({new_tok.vocab_size})"
                )
            for tok_id in range(old_tok.vocab_size):
                if old_tok.token_to_name(tok_id) != new_tok.token_to_name(tok_id):
                    raise ValueError(
                        f"Init checkpoint token {tok_id} ('{old_tok.token_to_name(tok_id)}') "
                        f"does not match target ('{new_tok.token_to_name(tok_id)}')"
                    )
        target_max_seq_len = max(ckpt_model_cfg.max_seq_len, train_config.context_length)
        target_rope_theta = (
            ckpt_model_cfg.rope_theta
            if train_config.rope_theta is None
            else float(train_config.rope_theta)
        )
        target_dropout = (
            float(dropout_override)
            if dropout_override is not None
            else (model_config.dropout if model_config is not None else ckpt_model_cfg.dropout)
        )
        resolved_model_config = replace(
            ckpt_model_cfg,
            vocab_size=vocab_size,
            max_seq_len=target_max_seq_len,
            rope_theta=target_rope_theta,
            dropout=target_dropout,
            gradient_checkpointing=train_config.gradient_checkpointing,
        )
        if model_config is not None and replace(
            model_config, gradient_checkpointing=False, dropout=0.0
        ) != replace(resolved_model_config, gradient_checkpointing=False, dropout=0.0):
            raise ValueError("Explicit model_config does not match init checkpoint model_config")
    elif model_config is not None:
        resolved_model_config = model_config
    else:
        preset_overrides: dict[str, Any] = {
            "vocab_size": vocab_size,
            "max_seq_len": train_config.context_length,
            "gradient_checkpointing": train_config.gradient_checkpointing,
        }
        if train_config.rope_theta is not None:
            preset_overrides["rope_theta"] = float(train_config.rope_theta)
        resolved_model_config = ModelConfig.from_preset(
            train_config.model_preset,
            **preset_overrides,
        )

    if resolved_model_config.vocab_size != vocab_size:
        raise ValueError(
            f"Model vocab_size ({resolved_model_config.vocab_size}) does not match "
            f"dataset vocab_size ({vocab_size})"
        )
    if train_config.context_length > resolved_model_config.max_seq_len:
        raise ValueError(
            f"context_length ({train_config.context_length}) exceeds "
            f"model max_seq_len ({resolved_model_config.max_seq_len})"
        )

    raw_model = PianoTransformer(resolved_model_config).to(device)
    optimizer = raw_model.configure_optimizers(
        weight_decay=train_config.weight_decay,
        learning_rate=train_config.learning_rate,
        betas=(train_config.beta1, train_config.beta2),
        device_type=device.type,
    )
    scaler = _create_grad_scaler(device.type, enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    new_token_start_id = train_config.new_token_start_id
    if resume_checkpoint is not None:
        raw_model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        if resume_checkpoint.get("scaler_state_dict") is not None and scaler.is_enabled():
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
        start_step = int(resume_checkpoint["step"])
        best_val_loss = float(resume_checkpoint.get("best_val_loss", float("inf")))
        if new_token_start_id is None:
            saved_start = resume_checkpoint.get("train_config", {}).get("new_token_start_id")
            if saved_start is not None:
                new_token_start_id = int(saved_start)
    elif init_checkpoint is not None:
        assert init_old_vocab_size is not None
        if init_old_vocab_size < vocab_size and new_token_start_id is None:
            new_token_start_id = init_old_vocab_size
        _load_warm_start_state_dict(
            raw_model,
            init_checkpoint["model_state_dict"],
            old_vocab_size=init_old_vocab_size,
            new_vocab_size=vocab_size,
        )
        if dist_ctx.is_master:
            src_step = init_checkpoint.get("step", "?")
            src_dtype = init_checkpoint.get("weights_dtype", "fp32")
            vocab_note = (
                f", vocab_ext={init_old_vocab_size}->{vocab_size}"
                if init_old_vocab_size < vocab_size
                else ""
            )
            ctx_note = (
                f", max_seq_len={init_old_max_seq_len}->{resolved_model_config.max_seq_len}"
                if init_old_max_seq_len is not None
                and resolved_model_config.max_seq_len != init_old_max_seq_len
                else ""
            )
            theta_note = (
                f", rope_theta={init_old_rope_theta:g}->{resolved_model_config.rope_theta:g}"
                if init_old_rope_theta is not None
                and resolved_model_config.rope_theta != init_old_rope_theta
                else ""
            )
            print(
                f"Warm-starting weights from {effective_init_from} "
                f"(source step={src_step}, dtype={src_dtype} -> fp32"
                f"{vocab_note}{ctx_note}{theta_note}; fresh AdamW, step=0)",
                flush=True,
            )

    if new_token_start_id != train_config.new_token_start_id:
        train_config = replace(train_config, new_token_start_id=new_token_start_id)

    scale_new_tokens = (
        new_token_start_id is not None
        and train_config.new_token_lr_mult != 1.0
        and 0 <= new_token_start_id < vocab_size
    )

    model: PianoTransformer | DDP = (
        DDP(
            raw_model,
            device_ids=[dist_ctx.local_rank] if device.type == "cuda" else None,
            output_device=dist_ctx.local_rank if device.type == "cuda" else None,
        )
        if dist_ctx.enabled
        else raw_model
    )

    param_count = raw_model.count_parameters()
    precision_label = str(autocast_dtype).replace("torch.", "") if autocast_dtype else "fp32"
    if dist_ctx.is_master:
        ddp_label = f", ddp_world={dist_ctx.world_size}" if dist_ctx.enabled else ""
        sdpa_label = ""
        if device.type == "cuda":
            gpu_name = torch.cuda.get_device_name(device)
            flash_ok = torch.backends.cuda.flash_sdp_enabled()
            mem_eff_ok = torch.backends.cuda.mem_efficient_sdp_enabled()
            math_ok = torch.backends.cuda.math_sdp_enabled()
            sdpa_label = (
                f", gpu={gpu_name}, sdpa=(flash={flash_ok},mem_eff={mem_eff_ok},math={math_ok})"
            )
        print(
            f"Training PianoTransformer ({param_count:,} params) on {device} "
            f"[precision={precision_label}, scaler={scaler.is_enabled()}, "
            f"grad_ckpt={resolved_model_config.gradient_checkpointing}, "
            f"max_seq_len={resolved_model_config.max_seq_len}, "
            f"rope_theta={resolved_model_config.rope_theta:g}{ddp_label}{sdpa_label}]",
            flush=True,
        )
        crop_label = (
            f", random_crop=True(bos={train_config.bos_sample_prob:.2f},"
            f"eos={train_config.eos_sample_prob:.2f})"
            if train_config.random_crop
            else ""
        )
        sampling_label = (
            f", sampling={train_config.piece_sampling}"
            if train_config.piece_sampling != "chunk"
            else ""
        )
        composer_label = (
            f", composer_sampling={train_config.composer_sampling}"
            f"(max_uncond={train_config.max_uncond_style_share:.2f})"
            if train_config.composer_sampling != "natural"
            else ""
        )
        len_label = (
            f", len_drop={train_config.length_dropout_prob:.2f}"
            if train_config.use_length_tokens
            else ", length=off"
        )
        profile_label = (
            f", profile_drop={train_config.profile_dropout_prob:.2f}"
            f"(all={train_config.all_profile_dropout_prob:.2f})"
            if train_config.use_profile_tokens
            else ""
        )
        piece_label = (
            f", max_piece_tok={train_config.max_piece_tokens}"
            if train_config.max_piece_tokens is not None
            else ""
        )
        if parsed_buckets is not None:
            bucket_spec = ",".join(f"{b.length}:{b.batch_size}" for b in parsed_buckets)
            batch_base = f"buckets({bucket_spec})"
        else:
            batch_base = str(train_config.batch_size)
        batch_label = (
            f"{batch_base}x{train_config.grad_accum_steps}x{dist_ctx.world_size}"
            if dist_ctx.enabled
            else f"{batch_base}x{train_config.grad_accum_steps}"
        )
        new_tok_label = (
            f" | new_tok_lr_mult={train_config.new_token_lr_mult:g}"
            f"(rows={new_token_start_id}..{vocab_size - 1})"
            if scale_new_tokens
            else ""
        )
        print(
            f"Data: train={len(train_dataset):,} chunks ({train_dataset.num_sequences} seqs), "
            f"val={len(val_dataset):,} chunks | "
            f"ctx={train_config.context_length}{sampling_label}{composer_label}{crop_label}, "
            f"pitch_shift=+/-{train_config.pitch_shift_range}, "
            f"time_stretch=+/-{train_config.time_stretch_range:.2f}, "
            f"style_drop={train_config.style_dropout_prob:.2f}"
            f"{len_label}{profile_label}{piece_label} | "
            f"batch={batch_label}{new_tok_label} | "
            f"steps={start_step}->{train_config.max_steps}",
            flush=True,
        )

    best_saved = best_path.is_file()
    best_inference_saved = best_inference_path.is_file()
    if start_step >= train_config.max_steps:
        if dist_ctx.is_master:
            print(
                f"Checkpoint already at step {start_step} >= max_steps ({train_config.max_steps}); "
                "nothing to train.",
                flush=True,
            )
        return TrainResult(
            final_step=start_step,
            best_val_loss=best_val_loss,
            last_train_loss=None,
            last_val_loss=None,
            latest_checkpoint=latest_path,
            best_checkpoint=best_path if best_saved else None,
            metrics_path=metrics_path,
            param_count=param_count,
            best_inference_checkpoint=best_inference_path if best_inference_saved else None,
        )

    pin_memory = device.type == "cuda"
    pad_id = raw_model.config.pad_token_id
    loader_generator = torch.Generator()
    loader_generator.manual_seed(train_config.seed + start_step + dist_ctx.rank)

    val_sampler: DistributedSampler[Any] | None = None
    if dist_ctx.enabled and len(val_dataset) > 0:
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=dist_ctx.world_size,
            rank=dist_ctx.rank,
            shuffle=False,
        )

    train_sampler: DistributedSampler[Any] | LengthBucketBatchSampler | None = None
    if parsed_buckets is not None:
        bucket_sampler = LengthBucketBatchSampler(
            train_dataset.chunk_lengths,
            parsed_buckets,
            shuffle=True,
            drop_last=False,
            seed=train_config.seed + start_step,
            num_replicas=dist_ctx.world_size,
            rank=dist_ctx.rank,
        )
        if len(bucket_sampler) == 0:
            raise ValueError(
                "LengthBucketBatchSampler produced 0 batches for "
                f"length_buckets='{train_config.length_buckets}'"
            )
        train_sampler = bucket_sampler
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=bucket_sampler,
            collate_fn=LengthBucketCollator(parsed_buckets, pad_id=pad_id),
            num_workers=train_config.num_workers,
            pin_memory=pin_memory,
            generator=loader_generator,
        )
        val_batch_size = parsed_buckets[-1].batch_size
        if dist_ctx.is_master:
            counts = bucket_sampler.bucket_counts()
            counts_summary = ", ".join(
                f"{b.length}:{b.batch_size}->{counts[b.length]:,}" for b in parsed_buckets
            )
            print(
                f"Length buckets: {counts_summary} chunks "
                f"({len(bucket_sampler):,} batches/epoch/rank) | "
                f"val_batch_size={val_batch_size}",
                flush=True,
            )
    else:
        if dist_ctx.enabled:
            train_drop_last = len(train_dataset) >= train_config.batch_size * dist_ctx.world_size
            train_sampler = DistributedSampler(
                train_dataset,
                num_replicas=dist_ctx.world_size,
                rank=dist_ctx.rank,
                shuffle=True,
                seed=train_config.seed + start_step,
                drop_last=train_drop_last,
            )
        else:
            train_drop_last = len(train_dataset) >= train_config.batch_size

        train_loader = DataLoader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=train_config.num_workers,
            pin_memory=pin_memory,
            drop_last=train_drop_last,
            generator=loader_generator,
        )
        val_batch_size = train_config.batch_size

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=train_config.num_workers,
        pin_memory=pin_memory,
    )

    if parsed_buckets is not None and train_config.bucket_warmup and device.type == "cuda":
        max_bucket = parsed_buckets[-1]
        if dist_ctx.is_master:
            print(
                f"Running CUDA allocator warmup for max bucket "
                f"[{max_bucket.batch_size}, {max_bucket.length}]...",
                flush=True,
            )
        _warmup_bucket_allocator(
            raw_model,
            optimizer,
            scaler,
            max_bucket=max_bucket,
            device=device,
            autocast_dtype=autocast_dtype,
        )

    batch_iter = _cycle_batches(train_loader, sampler=train_sampler)
    model.train()

    use_bucketed = parsed_buckets is not None
    # Deterministic reference token scale keeps per-micro-batch scaled losses O(1/grad_accum)
    # for FP16 GradScaler safety, then exact rescaling happens in FP32 after unscale_().
    ref_step_tokens = (
        max(b.length * b.batch_size for b in parsed_buckets) * train_config.grad_accum_steps
        if parsed_buckets is not None
        else 0
    )

    last_train_loss: float | None = None
    last_val_loss: float | None = None
    final_step = start_step
    interval_start = time.perf_counter()
    interval_tokens = 0

    with _GracefulSignalGuard() as signal_guard:
        for step in range(start_step + 1, train_config.max_steps + 1):
            lr = get_lr(step - 1, train_config)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            step_loss_sum = 0.0
            step_tokens = 0

            for micro_step in range(train_config.grad_accum_steps):
                input_ids, target_ids = next(batch_iter)
                valid_tokens = int((target_ids != pad_id).sum().item())
                input_ids = input_ids.to(device, non_blocking=pin_memory)
                target_ids = target_ids.to(device, non_blocking=pin_memory)
                step_tokens += valid_tokens

                sync_context = (
                    model.no_sync()
                    if isinstance(model, DDP) and micro_step < train_config.grad_accum_steps - 1
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with _autocast_context(device, autocast_dtype):
                        logits, loss = model(input_ids, targets=target_ids)
                        assert loss is not None
                        if use_bucketed:
                            if valid_tokens == 0:
                                scaled_loss = logits.sum() * 0.0
                            else:
                                scaled_loss = loss * (valid_tokens / ref_step_tokens)
                        elif valid_tokens == 0:
                            scaled_loss = logits.sum() * 0.0
                        else:
                            scaled_loss = loss / train_config.grad_accum_steps

                    if use_bucketed:
                        if valid_tokens > 0:
                            step_loss_sum += float(loss.item()) * valid_tokens
                    elif valid_tokens > 0:
                        accum_loss += float(loss.item()) / train_config.grad_accum_steps
                    scaler.scale(scaled_loss).backward()

            scaler.unscale_(optimizer)
            if use_bucketed:
                if dist_ctx.enabled:
                    step_stats = torch.tensor(
                        [step_loss_sum, float(step_tokens)], dtype=torch.float64, device=device
                    )
                    dist.all_reduce(step_stats, op=dist.ReduceOp.SUM)
                    global_loss_sum = float(step_stats[0].item())
                    global_step_tokens = int(step_stats[1].item())
                    if global_step_tokens > 0:
                        grad_rescale = (ref_step_tokens * dist_ctx.world_size) / global_step_tokens
                        accum_loss = global_loss_sum / global_step_tokens
                    else:
                        grad_rescale = 0.0
                        accum_loss = 0.0
                elif step_tokens > 0:
                    grad_rescale = ref_step_tokens / step_tokens
                    accum_loss = step_loss_sum / step_tokens
                else:
                    grad_rescale = 0.0
                    accum_loss = 0.0

                if grad_rescale != 1.0:
                    for param in raw_model.parameters():
                        if param.grad is not None:
                            param.grad.mul_(grad_rescale)

            if train_config.grad_clip > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(), train_config.grad_clip
                    ).item()
                )
            else:
                grad_norm = 0.0

            if scale_new_tokens:
                assert new_token_start_id is not None
                prev_new_emb = raw_model.token_embedding.weight.detach()[
                    new_token_start_id:
                ].clone()

            scaler.step(optimizer)
            scaler.update()

            if scale_new_tokens:
                assert new_token_start_id is not None
                # Decoupled AdamW step delta is strictly linear in lr, so scaling the update on
                # newly added rows is exact for lr_new = new_token_lr_mult * lr without breaking
                # weight tying, GradScaler skip semantics, or DDP synchronization.
                with torch.no_grad():
                    emb_slice = raw_model.token_embedding.weight[new_token_start_id:]
                    emb_slice.add_(
                        emb_slice - prev_new_emb,
                        alpha=train_config.new_token_lr_mult - 1.0,
                    )

            final_step = step
            last_train_loss = accum_loss
            interval_tokens += step_tokens

            sig_save = signal_guard.save_requested
            sig_stop = signal_guard.stop_requested
            if dist_ctx.enabled:
                sig_flags = torch.tensor(
                    [int(sig_save), int(sig_stop)], dtype=torch.int64, device=device
                )
                dist.all_reduce(sig_flags, op=dist.ReduceOp.MAX)
                sig_save = bool(sig_flags[0].item())
                sig_stop = bool(sig_flags[1].item())

            is_last_step = step == train_config.max_steps
            if (
                step % train_config.log_interval == 0
                or step == start_step + 1
                or is_last_step
                or sig_save
            ):
                logged_loss = accum_loss
                logged_tokens = interval_tokens
                if dist_ctx.enabled:
                    log_stats = torch.tensor(
                        [logged_loss, float(logged_tokens)], dtype=torch.float64, device=device
                    )
                    dist.all_reduce(log_stats, op=dist.ReduceOp.SUM)
                    logged_loss = float(log_stats[0].item()) / dist_ctx.world_size
                    logged_tokens = int(log_stats[1].item())
                last_train_loss = logged_loss
                elapsed = max(1e-6, time.perf_counter() - interval_start)
                tok_per_sec = logged_tokens / elapsed
                if dist_ctx.is_master:
                    print(
                        f"step={step:>5d}/{train_config.max_steps} | "
                        f"loss={logged_loss:.4f} | lr={lr:.2e} | grad_norm={grad_norm:.2f} | "
                        f"tok/s={tok_per_sec:,.0f} | dt={elapsed:.2f}s",
                        flush=True,
                    )
                    _append_metric(
                        metrics_path,
                        {
                            "type": "train",
                            "step": step,
                            "loss": round(logged_loss, 6),
                            "lr": lr,
                            "grad_norm": round(grad_norm, 4),
                            "tokens_per_sec": round(tok_per_sec, 1),
                            "elapsed_sec": round(elapsed, 3),
                        },
                    )
                interval_start = time.perf_counter()
                interval_tokens = 0

            should_eval = step % train_config.eval_interval == 0 or is_last_step
            should_save = step % train_config.save_interval == 0 or should_eval or sig_save

            if should_eval and len(val_dataset) > 0:
                eval_metrics = evaluate(
                    raw_model,
                    val_loader,
                    device=device,
                    autocast_dtype=autocast_dtype,
                    max_batches=train_config.eval_max_batches,
                )
                val_loss = eval_metrics["val_loss"]
                val_ppl = eval_metrics["val_ppl"]
                last_val_loss = val_loss
                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss = val_loss

                if dist_ctx.is_master:
                    print(
                        f"[eval] step={step:>5d} | val_loss={val_loss:.4f} | "
                        f"val_ppl={val_ppl:.2f} | best_val_loss={best_val_loss:.4f}"
                        + (" *" if improved else ""),
                        flush=True,
                    )
                    _append_metric(
                        metrics_path,
                        {
                            "type": "eval",
                            "step": step,
                            "val_loss": round(val_loss, 6),
                            "val_ppl": round(val_ppl, 4),
                            "best_val_loss": round(best_val_loss, 6),
                            "val_tokens": int(eval_metrics["val_tokens"]),
                        },
                    )

                    if improved:
                        save_checkpoint(
                            best_path,
                            model=raw_model,
                            optimizer=optimizer,
                            scaler=scaler,
                            step=step,
                            best_val_loss=best_val_loss,
                            tokenizer_config=tokenizer_config,
                            train_config=train_config,
                        )
                        save_inference_checkpoint(
                            best_inference_path,
                            model=raw_model,
                            step=step,
                            best_val_loss=best_val_loss,
                            tokenizer_config=tokenizer_config,
                        )
                        best_saved = True
                        best_inference_saved = True

            if should_save and dist_ctx.is_master:
                save_checkpoint(
                    latest_path,
                    model=raw_model,
                    optimizer=optimizer,
                    scaler=scaler,
                    step=step,
                    best_val_loss=best_val_loss,
                    tokenizer_config=tokenizer_config,
                    train_config=train_config,
                )
                if sig_save:
                    sig_label = signal_guard.last_signal_name or "SIGNAL"
                    action = "stopping gracefully" if sig_stop else "continuing"
                    print(
                        f"[signal] Received {sig_label}; saved {latest_path} at "
                        f"step={step} ({action})",
                        flush=True,
                    )
            if sig_save:
                signal_guard.clear_save()
            if sig_stop:
                break

    if dist_ctx.enabled:
        dist.barrier()

    return TrainResult(
        final_step=final_step,
        best_val_loss=best_val_loss,
        last_train_loss=last_train_loss,
        last_val_loss=last_val_loss,
        latest_checkpoint=latest_path,
        best_checkpoint=best_path if best_saved else None,
        metrics_path=metrics_path,
        param_count=param_count,
        best_inference_checkpoint=best_inference_path if best_inference_saved else None,
    )

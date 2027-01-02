"""Autoregressive MIDI token generation for PianoTransformer.

Strictly decoupled from audio rendering: loads checkpoints, encodes optional MIDI
prompts, runs conditioned autoregressive sampling with CFG, KV caching, and
anti-degeneration guards, and returns token sequences ready for MIDI decoding.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from nocturne.model import KVCache, ModelConfig, PianoTransformer
from nocturne.tokenizer import (
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    PROFILE_GROUP_ORDER,
    PianoTokenizer,
    TokenizerConfig,
)

_DRY_MAX_PENALTY = 1e6
INFERENCE_PRECISIONS: tuple[str, ...] = ("auto", "fp32", "fp16", "bf16")
_VALID_STYLE_BLENDS = ("poe", "moe")
_VALID_STYLE_INTERPS = ("cosine", "linear", "step")
_VALID_STYLE_PRESETS = ("constant", "arch", "fade", "cycle")
_DEFAULT_MORPH_MIN_WEIGHT = 0.10
_DEFAULT_MORPH_MAX_WEIGHT = 0.90


@dataclass(frozen=True)
class StyleKeyframe:
    """Normalized non-negative style weight vector at a musical timestamp (seconds)."""

    time_sec: float
    weights: tuple[float, ...]


@dataclass(frozen=True)
class StyleSchedule:
    """Multi-composer static blend or time-varying style morphing schedule.

    Supports 1..K canonical styles blended via ``poe`` (log-probability geometric
    mean) or ``moe`` (probability arithmetic mean), interpolated over real musical
    seconds using ``cosine``, ``linear``, or ``step`` curves, or driven
    by an optional Python callback ``weight_fn(elapsed_sec) -> Mapping[str, float]``.
    """

    styles: tuple[str, ...]
    token_ids: tuple[int, ...]
    keyframes: tuple[StyleKeyframe, ...]
    interpolation: str = "cosine"
    blend_mode: str = "poe"
    weight_fn: Callable[[float], Mapping[str, float]] | None = None

    def __post_init__(self) -> None:
        if not self.styles or len(self.styles) != len(self.token_ids):
            raise ValueError("StyleSchedule requires non-empty matching styles and token_ids")
        if self.interpolation not in _VALID_STYLE_INTERPS:
            raise ValueError(
                f"interpolation must be one of {_VALID_STYLE_INTERPS}, got {self.interpolation!r}"
            )
        if self.blend_mode not in _VALID_STYLE_BLENDS:
            raise ValueError(
                f"blend_mode must be one of {_VALID_STYLE_BLENDS}, got {self.blend_mode!r}"
            )
        if not self.keyframes:
            raise ValueError("StyleSchedule requires at least one keyframe")
        prev_t: float | None = None
        for kf in self.keyframes:
            if not math.isfinite(kf.time_sec) or kf.time_sec < 0.0:
                raise ValueError(f"Keyframe time_sec must be finite and >= 0, got {kf.time_sec}")
            if prev_t is not None and kf.time_sec <= prev_t:
                raise ValueError(
                    f"Keyframe timestamps must be strictly increasing ({prev_t}s -> {kf.time_sec}s)"
                )
            if len(kf.weights) != len(self.styles):
                raise ValueError(
                    f"Keyframe at {kf.time_sec}s has {len(kf.weights)} weights, "
                    f"expected {len(self.styles)}"
                )
            if any(not math.isfinite(w) or w < 0.0 for w in kf.weights):
                raise ValueError(
                    f"Style weights must be finite and non-negative, got {kf.weights}"
                )
            if sum(kf.weights) <= 0.0:
                raise ValueError(f"Keyframe at {kf.time_sec}s must have positive total weight")
            prev_t = kf.time_sec

    @property
    def is_single_style(self) -> bool:
        return len(self.styles) == 1 and self.weight_fn is None

    @property
    def is_dynamic(self) -> bool:
        return len(self.keyframes) > 1 or self.weight_fn is not None

    def weights_at(
        self,
        elapsed_sec: float,
        tokenizer: PianoTokenizer | None = None,
    ) -> tuple[float, ...]:
        """Return normalized non-negative style weights at ``elapsed_sec``."""
        if self.weight_fn is not None:
            raw = self.weight_fn(elapsed_sec)
            if not isinstance(raw, Mapping) or not raw:
                raise ValueError("style weight_fn must return a non-empty mapping of style->weight")
            vec = [0.0] * len(self.styles)
            style_to_idx = {name: idx for idx, name in enumerate(self.styles)}
            for raw_name, raw_weight in raw.items():
                w = float(raw_weight)
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError(
                        f"weight_fn returned invalid weight {raw_weight!r} for {raw_name!r}"
                    )
                if raw_name in style_to_idx:
                    idx = style_to_idx[raw_name]
                elif tokenizer is not None:
                    canon = tokenizer.composer_to_style_name(raw_name)
                    if canon not in style_to_idx:
                        raise ValueError(
                            f"weight_fn returned style {raw_name!r} ({canon}) not in "
                            f"schedule styles {self.styles}"
                        )
                    idx = style_to_idx[canon]
                else:
                    raise ValueError(
                        f"weight_fn returned unknown style {raw_name!r} not in {self.styles}"
                    )
                vec[idx] += w
            total = sum(vec)
            if total <= 0.0:
                raise ValueError(
                    f"weight_fn returned non-positive total weight at t={elapsed_sec:.2f}s"
                )
            return tuple(w / total for w in vec)

        if len(self.keyframes) == 1 or elapsed_sec <= self.keyframes[0].time_sec:
            return self.keyframes[0].weights
        if elapsed_sec >= self.keyframes[-1].time_sec:
            return self.keyframes[-1].weights

        for left, right in zip(self.keyframes, self.keyframes[1:]):
            if left.time_sec <= elapsed_sec <= right.time_sec:
                if self.interpolation == "step":
                    return left.weights
                span = right.time_sec - left.time_sec
                u = (elapsed_sec - left.time_sec) / span if span > 0.0 else 1.0
                if self.interpolation == "linear":
                    alpha = u
                else:
                    alpha = 0.5 * (1.0 - math.cos(math.pi * u))
                return tuple(
                    (1.0 - alpha) * a + alpha * b for a, b in zip(left.weights, right.weights)
                )
        return self.keyframes[-1].weights

    def describe(self) -> str:
        """Return a concise human-readable description for CLI logs."""
        if self.is_single_style:
            return self.styles[0]
        short = [
            s.removeprefix("COMPOSER_") if s.startswith("COMPOSER_") else s for s in self.styles
        ]
        if self.weight_fn is not None:
            return f"{self.blend_mode}[custom_fn({','.join(short)})]"
        if len(self.keyframes) == 1:
            parts = [f"{name}:{w:.2f}" for name, w in zip(short, self.keyframes[0].weights)]
            return f"{self.blend_mode}[{','.join(parts)}]"
        frames: list[str] = []
        for kf in self.keyframes:
            parts = [f"{name}:{w:.2f}" for name, w in zip(short, kf.weights) if w > 0.0]
            frames.append(f"{kf.time_sec:g}s={'+'.join(parts)}")
        return f"{self.blend_mode}/{self.interpolation}[{' -> '.join(frames)}]"


def _parse_seconds_token(raw: str) -> float:
    text = raw.strip().lower()
    if text.endswith("s"):
        text = text[:-1].strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid timestamp in style schedule: {raw!r} (expected seconds)"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Style schedule timestamp must be finite and >= 0s, got {raw!r}")
    return value


def _resolve_multi_style_name(raw_name: str, tokenizer: PianoTokenizer) -> str:
    cleaned = raw_name.strip()
    if not cleaned:
        raise ValueError("Empty style name in multi-style specification")
    canon = tokenizer.composer_to_style_name(cleaned)
    if canon == "STYLE_UNCOND" and cleaned.lower() not in {"uncond", "style_uncond", "none"}:
        raise ValueError(
            f"Unknown composer/style {raw_name!r} in multi-style specification "
            "(use 'uncond' explicitly for STYLE_UNCOND)"
        )
    return canon


def _parse_style_weight_entries(
    spec: str,
    tokenizer: PianoTokenizer,
) -> list[tuple[str, float]]:
    entries: list[tuple[str, float]] = []
    for raw_item in spec.split(","):
        item = raw_item.strip()
        if not item:
            raise ValueError(f"Empty entry in style specification: {spec!r}")
        if ":" in item:
            raw_name, raw_weight = item.rsplit(":", 1)
            try:
                weight = float(raw_weight.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid weight in style entry {item!r}") from exc
            if not math.isfinite(weight) or weight < 0.0:
                raise ValueError(
                    f"Style weights must be finite and non-negative (>= 0), got {item!r}"
                )
        else:
            raw_name, weight = item, 1.0
        canon = _resolve_multi_style_name(raw_name, tokenizer)
        entries.append((canon, weight))
    if not entries:
        raise ValueError(f"Style specification must contain at least one style: {spec!r}")
    return entries


def _normalize_weights(weights: Sequence[float], context: str) -> tuple[float, ...]:
    total = float(sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Total style weight must be > 0 for {context}, got {weights}")
    return tuple(float(w) / total for w in weights)


def _parse_style_curve_spec(
    style_curve: str | None,
    *,
    default_duration_sec: float | None,
) -> tuple[str, float | None, str]:
    """Parse ``--style-curve`` into ``(preset, duration_sec, interpolation)``."""
    if style_curve is None or not style_curve.strip():
        return "constant", None, "cosine"
    parts = [part.strip().lower() for part in style_curve.split(":") if part.strip()]
    if not parts:
        return "constant", None, "cosine"
    head = parts[0]
    if head in _VALID_STYLE_INTERPS:
        if len(parts) > 1:
            raise ValueError(f"Unexpected extra segments in --style-curve {style_curve!r}")
        return "constant", None, head
    if head not in _VALID_STYLE_PRESETS:
        raise ValueError(
            f"Unknown --style-curve preset {head!r}; expected one of "
            f"{_VALID_STYLE_PRESETS + _VALID_STYLE_INTERPS}"
        )
    if head == "constant":
        if len(parts) > 1:
            raise ValueError(f"'constant' curve does not accept parameters: {style_curve!r}")
        return "constant", None, "cosine"

    duration_sec: float | None = None
    interp = "cosine"
    for extra in parts[1:]:
        if extra in _VALID_STYLE_INTERPS:
            interp = extra
        else:
            if duration_sec is not None:
                raise ValueError(f"Duplicate duration in --style-curve {style_curve!r}")
            duration_sec = _parse_seconds_token(extra)
    if duration_sec is None:
        if default_duration_sec is not None:
            duration_sec = default_duration_sec
        else:
            duration_sec = 240.0 if head == "cycle" else 180.0
    if duration_sec <= 0.0:
        raise ValueError(f"Style curve duration must be > 0s, got {duration_sec}")
    return head, duration_sec, interp


def parse_style_schedule(
    style: str,
    tokenizer: PianoTokenizer,
    *,
    style_curve: str | None = None,
    style_blend: str = "poe",
    target_duration_sec: float | None = None,
) -> StyleSchedule:
    """Parse ``--style``, ``--style-curve``, and ``--style-blend`` into a ``StyleSchedule``.

    Supported ``style`` syntax:
      - Single style: ``"chopin"`` (unknown names map to ``STYLE_UNCOND``)
      - Static multi-style: ``"ravel:0.5,chopin:0.5"`` or ``"ravel,chopin,debussy"``
      - Custom keyframes (real seconds):
        ``"0s=chopin:0.9,debussy:0.1; 90s=chopin:0.1,debussy:0.9; 180s=chopin:0.9,debussy:0.1"``
    """
    if style_blend not in _VALID_STYLE_BLENDS:
        raise ValueError(
            f"style_blend must be one of {_VALID_STYLE_BLENDS}, got {style_blend!r}"
        )

    raw = style.strip()
    is_keyframe_spec = "=" in raw or ";" in raw
    is_multi_spec = "," in raw or ":" in raw

    if not is_keyframe_spec and not is_multi_spec:
        preset, _, interp = _parse_style_curve_spec(
            style_curve, default_duration_sec=target_duration_sec
        )
        if preset != "constant":
            raise ValueError(
                f"--style-curve {preset!r} requires at least 2 styles in --style, got {style!r}"
            )
        canon = tokenizer.composer_to_style_name(raw)
        return StyleSchedule(
            styles=(canon,),
            token_ids=(tokenizer.style_to_token(canon),),
            keyframes=(StyleKeyframe(time_sec=0.0, weights=(1.0,)),),
            interpolation=interp,
            blend_mode=style_blend,
        )

    if is_keyframe_spec:
        preset, _, interp = _parse_style_curve_spec(
            style_curve, default_duration_sec=target_duration_sec
        )
        if preset != "constant":
            raise ValueError(
                f"Cannot combine preset --style-curve {style_curve!r} with explicit keyframes "
                "(pass only an interpolation name like 'cosine', 'linear', or 'step')"
            )
        raw_frames = [chunk.strip() for chunk in raw.split(";") if chunk.strip()]
        if not raw_frames:
            raise ValueError(f"Empty keyframe style specification: {style!r}")
        parsed_frames: list[tuple[float, list[tuple[str, float]]]] = []
        style_order: list[str] = []
        seen: set[str] = set()
        for frame in raw_frames:
            if "=" not in frame:
                raise ValueError(
                    f"Keyframe {frame!r} must have format '<sec>s=<style[:weight],...>'"
                )
            raw_time, raw_mix = frame.split("=", 1)
            time_sec = _parse_seconds_token(raw_time)
            entries = _parse_style_weight_entries(raw_mix, tokenizer)
            for canon, _ in entries:
                if canon not in seen:
                    seen.add(canon)
                    style_order.append(canon)
            parsed_frames.append((time_sec, entries))

        style_to_idx = {name: idx for idx, name in enumerate(style_order)}
        keyframes: list[StyleKeyframe] = []
        for time_sec, entries in parsed_frames:
            vec = [0.0] * len(style_order)
            for canon, w in entries:
                vec[style_to_idx[canon]] += w
            keyframes.append(
                StyleKeyframe(
                    time_sec=time_sec,
                    weights=_normalize_weights(vec, f"keyframe at {time_sec:g}s"),
                )
            )
        return StyleSchedule(
            styles=tuple(style_order),
            token_ids=tuple(tokenizer.style_to_token(s) for s in style_order),
            keyframes=tuple(keyframes),
            interpolation=interp,
            blend_mode=style_blend,
        )

    # Static multi-style list (optionally paired with a preset --style-curve).
    entries = _parse_style_weight_entries(raw, tokenizer)
    style_order = []
    agg_weights: dict[str, float] = {}
    for canon, w in entries:
        if canon not in agg_weights:
            style_order.append(canon)
            agg_weights[canon] = 0.0
        agg_weights[canon] += w

    preset, duration_sec, interp = _parse_style_curve_spec(
        style_curve, default_duration_sec=target_duration_sec
    )
    k = len(style_order)
    token_ids = tuple(tokenizer.style_to_token(s) for s in style_order)

    if preset == "constant":
        norm_w = _normalize_weights([agg_weights[s] for s in style_order], f"style={style!r}")
        return StyleSchedule(
            styles=tuple(style_order),
            token_ids=token_ids,
            keyframes=(StyleKeyframe(time_sec=0.0, weights=norm_w),),
            interpolation=interp,
            blend_mode=style_blend,
        )

    assert duration_sec is not None
    lo, hi = _DEFAULT_MORPH_MIN_WEIGHT, _DEFAULT_MORPH_MAX_WEIGHT
    if preset in ("arch", "fade"):
        if k != 2:
            raise ValueError(
                f"--style-curve {preset!r} requires exactly 2 distinct styles, "
                f"got {k} ({style_order})"
            )
        if preset == "fade":
            preset_frames = (
                StyleKeyframe(time_sec=0.0, weights=(hi, lo)),
                StyleKeyframe(time_sec=duration_sec, weights=(lo, hi)),
            )
        else:
            preset_frames = (
                StyleKeyframe(time_sec=0.0, weights=(hi, lo)),
                StyleKeyframe(time_sec=duration_sec * 0.5, weights=(lo, hi)),
                StyleKeyframe(time_sec=duration_sec, weights=(hi, lo)),
            )
    else:  # preset == "cycle"
        if k < 2:
            raise ValueError(
                f"--style-curve 'cycle' requires at least 2 distinct styles, "
                f"got {k} ({style_order})"
            )
        other_w = lo / float(k - 1)
        preset_frames_list: list[StyleKeyframe] = []
        for idx in range(k + 1):
            active = idx % k
            vec = tuple(hi if s_idx == active else other_w for s_idx in range(k))
            preset_frames_list.append(
                StyleKeyframe(time_sec=duration_sec * (idx / float(k)), weights=vec)
            )
        preset_frames = tuple(preset_frames_list)

    return StyleSchedule(
        styles=tuple(style_order),
        token_ids=token_ids,
        keyframes=preset_frames,
        interpolation=interp,
        blend_mode=style_blend,
    )


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for autoregressive MIDI token sampling."""

    max_new_tokens: int = 512
    min_new_tokens: int = 0
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    repetition_penalty: float = 1.0
    repetition_window: int = 64
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 8
    dry_penalty_last_n: int = 2048
    max_consecutive_time_shifts: int | None = None
    max_silence_sec: float | None = None
    max_silent_pedals: int | None = None
    style: str = "uncond"
    style_curve: str | None = None
    style_blend: str = "poe"
    length: str | None = None
    pace: str | None = None
    texture: str | None = None
    voicing: str | None = None
    dynamics: str | None = None
    harmony: str | None = None
    energy: str | None = None
    target_duration_sec: float | None = None
    cfg_scale: float = 1.0
    cfg_max_tokens: int | None = None
    use_cache: bool = True
    seed: int | None = None
    allow_eos: bool = True
    eos_token_id: int = EOS_TOKEN_ID
    pad_token_id: int = PAD_TOKEN_ID

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {self.max_new_tokens}")
        if self.min_new_tokens < 0:
            raise ValueError(f"min_new_tokens must be >= 0, got {self.min_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 when set, got {self.top_k}")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be finite and >= 1.0, got {self.repetition_penalty}"
            )
        if self.repetition_window < 1:
            raise ValueError(f"repetition_window must be >= 1, got {self.repetition_window}")
        if not math.isfinite(self.dry_multiplier) or self.dry_multiplier < 0.0:
            raise ValueError(
                f"dry_multiplier must be finite and >= 0.0, got {self.dry_multiplier}"
            )
        if not math.isfinite(self.dry_base) or self.dry_base < 1.0:
            raise ValueError(f"dry_base must be finite and >= 1.0, got {self.dry_base}")
        if self.dry_allowed_length < 1:
            raise ValueError(f"dry_allowed_length must be >= 1, got {self.dry_allowed_length}")
        if self.dry_penalty_last_n < 1:
            raise ValueError(f"dry_penalty_last_n must be >= 1, got {self.dry_penalty_last_n}")
        if self.max_consecutive_time_shifts is not None and self.max_consecutive_time_shifts < 1:
            raise ValueError(
                "max_consecutive_time_shifts must be >= 1 when set, "
                f"got {self.max_consecutive_time_shifts}"
            )
        if self.max_silence_sec is not None and (
            not math.isfinite(self.max_silence_sec) or self.max_silence_sec <= 0.0
        ):
            raise ValueError(
                f"max_silence_sec must be finite and > 0.0 when set, got {self.max_silence_sec}"
            )
        if self.max_silent_pedals is not None and self.max_silent_pedals < 0:
            raise ValueError(
                "max_silent_pedals must be >= 0 when set, "
                f"got {self.max_silent_pedals}"
            )
        if self.target_duration_sec is not None and (
            not math.isfinite(self.target_duration_sec) or self.target_duration_sec <= 0.0
        ):
            raise ValueError(
                "target_duration_sec must be finite and > 0.0 when set, "
                f"got {self.target_duration_sec}"
            )
        if not math.isfinite(self.cfg_scale) or self.cfg_scale < 1.0:
            raise ValueError(f"cfg_scale must be finite and >= 1.0, got {self.cfg_scale}")
        if self.cfg_max_tokens is not None and self.cfg_max_tokens < 1:
            raise ValueError(
                f"cfg_max_tokens must be >= 1 when set, got {self.cfg_max_tokens}"
            )
        if self.style_blend not in _VALID_STYLE_BLENDS:
            raise ValueError(
                f"style_blend must be one of {_VALID_STYLE_BLENDS}, got {self.style_blend!r}"
            )
        if self.eos_token_id < 0:
            raise ValueError(f"eos_token_id must be >= 0, got {self.eos_token_id}")
        if self.pad_token_id < 0:
            raise ValueError(f"pad_token_id must be >= 0, got {self.pad_token_id}")

    def profile_values(self) -> dict[str, str | None]:
        """Return mapping of profile group -> configured conditioning value (or None)."""
        return {
            "pace": self.pace,
            "texture": self.texture,
            "voicing": self.voicing,
            "dynamics": self.dynamics,
            "harmony": self.harmony,
            "energy": self.energy,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> GenerationConfig:
        return cls(**payload)


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve 'auto' to cuda -> mps -> cpu, or return the explicitly requested device."""
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _has_native_cuda_bf16() -> bool:
    """Return True only when the active CUDA GPU supports hardware (non-emulated) BF16."""
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch.cuda.is_bf16_supported())


def resolve_inference_dtype(precision: str, device: torch.device) -> torch.dtype:
    """Resolve inference precision ('auto', 'fp32', 'fp16', 'bf16') to a torch.dtype."""
    if precision not in INFERENCE_PRECISIONS:
        raise ValueError(f"precision must be one of {INFERENCE_PRECISIONS}, got {precision!r}")
    if precision == "fp32":
        return torch.float32
    if precision == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if _has_native_cuda_bf16() else torch.float16
        if device.type == "mps":
            return torch.float16
        return torch.float32
    if precision == "fp16":
        if device.type == "cpu":
            raise ValueError(
                "Precision 'fp16' is not supported on CPU; use 'fp32', 'bf16', or 'auto'"
            )
        return torch.float16
    return torch.bfloat16


def load_checkpoint_for_generation(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
    precision: str = "auto",
) -> tuple[PianoTransformer, PianoTokenizer]:
    """Load a PianoTransformer and matching PianoTokenizer from a training checkpoint.

    Expected checkpoint payload contract:
      - ``checkpoint["model_state_dict"]``: state dict for ``PianoTransformer``
      - ``checkpoint["model_config"]``: dict passed to ``ModelConfig.from_dict(...)``
      - ``checkpoint["tokenizer_config"]``: optional dict passed to
        ``TokenizerConfig.from_dict(...)`` (defaults to ``TokenizerConfig()``)
    """
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    resolved_device = resolve_device(device)
    resolved_dtype = resolve_inference_dtype(precision, resolved_device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict in {path}, got {type(checkpoint).__name__}")
    for required_key in ("model_config", "model_state_dict"):
        if required_key not in checkpoint:
            raise KeyError(f"Checkpoint {path} is missing required key '{required_key}'")

    model_config = ModelConfig.from_dict(checkpoint["model_config"])
    raw_tokenizer_config = checkpoint.get("tokenizer_config")
    tokenizer_config = (
        TokenizerConfig.from_dict(raw_tokenizer_config)
        if raw_tokenizer_config is not None
        else TokenizerConfig()
    )
    tokenizer = PianoTokenizer(tokenizer_config)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) does not match "
            f"checkpoint model vocab_size ({model_config.vocab_size})"
        )

    model = PianoTransformer(model_config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device=resolved_device, dtype=resolved_dtype)
    if resolved_dtype != torch.float32:
        # Keep precomputed RoPE tables in float32 for accurate long-context rotation.
        model.rope_cos = model.rope_cos.float()
        model.rope_sin = model.rope_sin.float()
    model.eval()
    return model, tokenizer


def encode_prompt_midi(
    midi_path: str | Path,
    tokenizer: PianoTokenizer,
    *,
    max_tokens: int | None = None,
) -> list[int]:
    """Encode a seed MIDI file into prompt tokens (``[BOS, events...]``, without style or EOS)."""
    if max_tokens is not None and max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1 when set, got {max_tokens}")
    tokens = tokenizer.encode_midi_file(midi_path, add_bos=True, add_eos=False)
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    return tokens


def apply_repetition_penalty(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply sign-aware CTRL / HuggingFace repetition penalty over unique recent tokens.

    For each unique token ID present in ``recent_tokens`` (per row in the batch):
      - positive logits are divided by ``penalty``
      - non-positive logits are multiplied by ``penalty``
    """
    if not math.isfinite(penalty) or penalty < 1.0:
        raise ValueError(f"repetition_penalty must be finite and >= 1.0, got {penalty}")
    if penalty == 1.0 or recent_tokens.numel() == 0:
        return logits

    if logits.ndim == 1 and recent_tokens.ndim == 1:
        penalized = logits.to(dtype=torch.float32).clone()
        unique_tokens = recent_tokens.unique()
        scores = penalized[unique_tokens]
        penalized[unique_tokens] = torch.where(scores > 0, scores / penalty, scores * penalty)
        return penalized

    if logits.ndim != 2 or recent_tokens.ndim != 2 or logits.size(0) != recent_tokens.size(0):
        raise ValueError(
            "Expected matching 1D or 2D (batch, ...) tensors, got "
            f"logits={tuple(logits.shape)} and recent_tokens={tuple(recent_tokens.shape)}"
        )

    penalized = logits.to(dtype=torch.float32).clone()
    for row_idx in range(penalized.size(0)):
        unique_tokens = recent_tokens[row_idx].unique()
        scores = penalized[row_idx, unique_tokens]
        penalized[row_idx, unique_tokens] = torch.where(
            scores > 0, scores / penalty, scores * penalty
        )
    return penalized


def _dry_suffix_match_lengths(
    seq: list[int],
    allowed_length: int,
    max_scan_len: int,
) -> dict[int, int]:
    """Map each candidate next token to its longest repeated suffix match >= allowed_length."""
    n = len(seq)
    if n <= allowed_length:
        return {}
    last_tok = seq[-1]
    prev_tok = seq[-2] if allowed_length >= 2 else None
    cand_max: dict[int, int] = {}
    pos = allowed_length - 1
    end = n - 1
    while True:
        try:
            idx = seq.index(last_tok, pos, end)
        except ValueError:
            break
        pos = idx + 1
        if prev_tok is not None and seq[idx - 1] != prev_tok:
            continue
        match_len = 1
        limit = min(idx + 1, max_scan_len)
        while match_len < limit and seq[idx - match_len] == seq[n - 1 - match_len]:
            match_len += 1
        if match_len >= allowed_length:
            cand = seq[idx + 1]
            if match_len > cand_max.get(cand, 0):
                cand_max[cand] = match_len
    return cand_max


def apply_dry_penalty(
    logits: torch.Tensor,
    recent_tokens: torch.Tensor,
    *,
    multiplier: float,
    base: float = 1.75,
    allowed_length: int = 8,
    note_on_range: tuple[int, int] | None = None,
    exempt_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Apply sequence-level DRY (Don't Repeat Yourself) anti-loop penalty to logits.

    For every candidate token ``c`` whose emission would extend an earlier repeated
    suffix of length ``match_len >= allowed_length`` within ``recent_tokens``:

        ``logits[c] -= multiplier * (base ** (match_len - allowed_length))``

    When ``note_on_range=(start, end)`` is provided, checks both the raw token stream
    and the filtered ``NOTE_ON`` pitch subsequence (keeping the longest match per
    candidate token) so pitch loops with velocity/duration/timing jitter are caught.
    Tokens in ``exempt_token_ids`` (such as EOS and PAD) are never penalized.
    """
    if not math.isfinite(multiplier) or multiplier < 0.0:
        raise ValueError(f"dry_multiplier must be finite and >= 0.0, got {multiplier}")
    if not math.isfinite(base) or base < 1.0:
        raise ValueError(f"dry_base must be finite and >= 1.0, got {base}")
    if allowed_length < 1:
        raise ValueError(f"dry_allowed_length must be >= 1, got {allowed_length}")
    if multiplier == 0.0 or recent_tokens.numel() == 0:
        return logits

    is_1d = logits.ndim == 1 and recent_tokens.ndim == 1
    if not is_1d and (
        logits.ndim != 2 or recent_tokens.ndim != 2 or logits.size(0) != recent_tokens.size(0)
    ):
        raise ValueError(
            "Expected matching 1D or 2D (batch, ...) tensors, got "
            f"logits={tuple(logits.shape)} and recent_tokens={tuple(recent_tokens.shape)}"
        )

    penalty_cap = max(_DRY_MAX_PENALTY, multiplier)
    if base == 1.0 or multiplier >= penalty_cap:
        max_scan_len = allowed_length
    else:
        max_scan_len = allowed_length + math.ceil(math.log(penalty_cap / multiplier, base))

    vocab_size = logits.size(-1)
    exempt_set = set(exempt_token_ids)
    rows: list[list[int]] = [recent_tokens.tolist()] if is_1d else recent_tokens.tolist()

    row_penalties: list[dict[int, float]] = []
    any_penalty = False
    for row in rows:
        matches = _dry_suffix_match_lengths(row, allowed_length, max_scan_len)
        if note_on_range is not None:
            note_start, note_end = note_on_range
            pitches = [tok for tok in row if note_start <= tok < note_end]
            pitch_matches = _dry_suffix_match_lengths(pitches, allowed_length, max_scan_len)
            for cand, match_len in pitch_matches.items():
                if match_len > matches.get(cand, 0):
                    matches[cand] = match_len

        penalties: dict[int, float] = {}
        for cand, match_len in matches.items():
            if cand in exempt_set or not (0 <= cand < vocab_size):
                continue
            penalties[cand] = min(
                penalty_cap, multiplier * (base ** (match_len - allowed_length))
            )
        if penalties:
            any_penalty = True
        row_penalties.append(penalties)

    if not any_penalty:
        return logits

    penalized = logits.to(dtype=torch.float32).clone()
    if is_1d:
        indices = torch.tensor(list(row_penalties[0].keys()), dtype=torch.long, device=logits.device)
        deltas = torch.tensor(
            list(row_penalties[0].values()), dtype=torch.float32, device=logits.device
        )
        penalized[indices] -= deltas
        return penalized

    for row_idx, penalties in enumerate(row_penalties):
        if not penalties:
            continue
        indices = torch.tensor(list(penalties.keys()), dtype=torch.long, device=logits.device)
        deltas = torch.tensor(list(penalties.values()), dtype=torch.float32, device=logits.device)
        penalized[row_idx, indices] -= deltas
    return penalized


def _count_trailing_time_shifts(
    sequences: torch.Tensor,
    ts_start: int,
    ts_end: int,
) -> torch.Tensor:
    """Count trailing consecutive time-shift tokens for each sequence in the batch."""
    is_ts = (sequences >= ts_start) & (sequences < ts_end)
    rev_non_ts = (~is_ts).flip(dims=[1])
    return (rev_non_ts.to(dtype=torch.long).cumsum(dim=1) == 0).sum(dim=1)


def _time_shift_bins_tensor(
    tokenizer: PianoTokenizer,
    device: torch.device,
) -> torch.Tensor:
    """Return a 1D long tensor mapping TIME_SHIFT bin index -> milliseconds."""
    return torch.tensor(tokenizer.time_shift_bins_ms, dtype=torch.long, device=device)


def _duration_bins_tensor(
    tokenizer: PianoTokenizer,
    device: torch.device,
) -> torch.Tensor:
    """Return a 1D long tensor mapping DURATION bin index -> milliseconds."""
    return torch.tensor(tokenizer.duration_bins_ms, dtype=torch.long, device=device)


def _init_silence_pedal_state(
    sequences: torch.Tensor,
    tokenizer: PianoTokenizer,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scan prompt sequences to initialize acoustic-silence and pedal guard tensors.

    Mirrors ``PianoTokenizer.decode_to_midi`` note/duration/pedal semantics and returns
    ``(max_note_end_ms, pending_note_onset_ms, silent_pedals, pedal_on, prev_is_velocity)``.
    """
    device = sequences.device
    note_start = tokenizer.note_on_offset
    note_end = tokenizer.duration_offset
    dur_start = tokenizer.duration_offset
    dur_end = tokenizer.velocity_offset
    vel_start = tokenizer.velocity_offset
    vel_end = tokenizer.time_shift_offset
    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    pedal_off_id = tokenizer.pedal_off_id
    pedal_on_id = tokenizer.pedal_on_id
    dur_bins = tokenizer.duration_bins_ms
    ts_bins = tokenizer.time_shift_bins_ms
    default_dur_ms = int(tokenizer.config.default_duration_ms)

    max_ends: list[int] = []
    pending_onsets: list[int] = []
    s_pedals_list: list[int] = []
    pedal_on_list: list[bool] = []
    prev_vel_list: list[bool] = []

    for row in sequences.tolist():
        cur_ms = 0
        end_ms = 0
        pending_onset = -1
        s_pedals = 0
        p_on = False
        last_vel = False
        for raw_tok in row:
            tok = int(raw_tok)
            if dur_start <= tok < dur_end:
                if pending_onset >= 0:
                    end_ms = max(end_ms, pending_onset + dur_bins[tok - dur_start])
                    pending_onset = -1
                last_vel = False
                continue
            if pending_onset >= 0:
                end_ms = max(end_ms, pending_onset + default_dur_ms)
                pending_onset = -1
            if note_start <= tok < note_end:
                pending_onset = cur_ms
                end_ms = max(end_ms, cur_ms)
                s_pedals = 0
                last_vel = False
            elif vel_start <= tok < vel_end:
                last_vel = True
            elif ts_start <= tok < ts_end:
                cur_ms += ts_bins[tok - ts_start]
                last_vel = False
            elif tok == pedal_off_id:
                if p_on:
                    p_on = False
                    s_pedals += 1
                last_vel = False
            elif tok == pedal_on_id:
                if not p_on:
                    p_on = True
                    s_pedals += 1
                last_vel = False
            else:
                last_vel = False

        max_ends.append(end_ms)
        pending_onsets.append(pending_onset)
        s_pedals_list.append(s_pedals)
        pedal_on_list.append(p_on)
        prev_vel_list.append(last_vel)

    return (
        torch.tensor(max_ends, dtype=torch.long, device=device),
        torch.tensor(pending_onsets, dtype=torch.long, device=device),
        torch.tensor(s_pedals_list, dtype=torch.long, device=device),
        torch.tensor(pedal_on_list, dtype=torch.bool, device=device),
        torch.tensor(prev_vel_list, dtype=torch.bool, device=device),
    )


def _compute_elapsed_ms(
    sequences: torch.Tensor,
    tokenizer: PianoTokenizer,
    ts_bins_ms: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute elapsed musical time in milliseconds per sequence from piecewise TIME_SHIFT bins."""
    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    bins = (
        ts_bins_ms
        if ts_bins_ms is not None
        else _time_shift_bins_tensor(tokenizer, sequences.device)
    )
    is_ts = (sequences >= ts_start) & (sequences < ts_end)
    bin_indices = (sequences - ts_start).clamp(0, bins.numel() - 1)
    deltas = torch.where(is_ts, bins[bin_indices], 0)
    return deltas.sum(dim=1, dtype=torch.long)


def compute_sequence_duration_sec(
    token_ids: Sequence[int],
    tokenizer: PianoTokenizer,
) -> float:
    """Compute elapsed musical duration in seconds from piecewise TIME_SHIFT tokens up to EOS."""
    ts_start = tokenizer.time_shift_offset
    ts_end = tokenizer.pedal_off_id
    total_ms = 0
    for raw_token in token_ids:
        token_id = int(raw_token)
        if token_id == tokenizer.eos_id:
            break
        if ts_start <= token_id < ts_end:
            total_ms += tokenizer.time_shift_token_to_ms(token_id)
    return total_ms / 1000.0


def filter_logits(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    forbidden_token_ids: Sequence[int] = (),
) -> torch.Tensor:
    """Apply forbidden-token masking, temperature scaling, top-k, and top-p filtering."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0 for logit filtering, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1 when set, got {top_k}")
    if top_p is not None and not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")

    filtered = logits.to(dtype=torch.float32).clone()

    # Mask forbidden tokens before top-k / top-p so they cannot occupy probability mass.
    for token_id in forbidden_token_ids:
        filtered[..., token_id] = float("-inf")

    if temperature != 1.0:
        filtered = filtered / temperature

    vocab_size = filtered.size(-1)
    if top_k is not None and top_k < vocab_size:
        kth_values = torch.topk(filtered, k=top_k, dim=-1).values[..., -1:]
        filtered = filtered.masked_fill(filtered < kth_values, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        # Keep the minimal prefix whose cumulative probability reaches top_p
        # (always retaining the single highest-probability token).
        sorted_remove = (cumulative_probs - sorted_probs) >= top_p
        sorted_remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(sorted_remove, float("-inf"))
        filtered = torch.empty_like(filtered).scatter(-1, sorted_indices, sorted_logits)

    return filtered


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    forbidden_token_ids: Sequence[int] = (),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one next token ID per sequence from next-step logits.

    Uses greedy argmax when ``temperature == 0.0`` and multinomial sampling over
    filtered probabilities otherwise.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    if temperature == 0.0:
        masked = logits.to(dtype=torch.float32).clone()
        for token_id in forbidden_token_ids:
            masked[..., token_id] = float("-inf")
        return masked.argmax(dim=-1, keepdim=True)

    filtered = filter_logits(
        logits,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        forbidden_token_ids=forbidden_token_ids,
    )
    probs = F.softmax(filtered, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


def _build_context_window(
    sequences: torch.Tensor,
    tail_start: int,
    prefix_len: int,
) -> torch.Tensor:
    """Return `[prefix_tokens] + sequences[:, tail_start:]` preserving all static prefixes."""
    if tail_start <= prefix_len:
        return sequences
    return torch.cat([sequences[:, :prefix_len], sequences[:, tail_start:]], dim=1)


def _build_branch_batch(
    base_window: torch.Tensor,
    branch_style_ids: Sequence[int],
    *,
    uncond_branch_index: int | None = None,
    uncond_profile_ids: Sequence[int] = (),
    profile_slot_start: int = 2,
) -> torch.Tensor:
    """Stack one context window per branch along dim 0: ``(num_branches * B, T)``.

    Branch 0 uses ``base_window`` directly. Additional style branches preserve
    length/profile prefixes and substitute slot 0 with their style token ID.
    When ``uncond_branch_index`` is set, any configured ``uncond_profile_ids``
    replace the profile prefix slots starting at ``profile_slot_start`` so CFG
    drops both style and profile tokens to their unconditional/UNSPEC IDs.
    """
    if len(branch_style_ids) == 1:
        return base_window
    uncond_profile_tensor: torch.Tensor | None = (
        torch.tensor(uncond_profile_ids, dtype=base_window.dtype, device=base_window.device)
        if uncond_profile_ids
        else None
    )
    branches: list[torch.Tensor] = [base_window]
    for branch_idx, style_id in enumerate(branch_style_ids[1:], start=1):
        branch = base_window.clone()
        branch[:, 0] = style_id
        if (
            uncond_branch_index is not None
            and branch_idx == uncond_branch_index
            and uncond_profile_tensor is not None
        ):
            profile_end = profile_slot_start + uncond_profile_tensor.numel()
            branch[:, profile_slot_start:profile_end] = uncond_profile_tensor
        branches.append(branch)
    return torch.cat(branches, dim=0)


def _blend_style_logits(
    style_logits: torch.Tensor,
    weights: torch.Tensor,
    blend_mode: str,
) -> torch.Tensor:
    """Combine ``(K, B, V)`` per-style logits with ``(K, B, 1)`` weights via PoE or MoE."""
    if style_logits.size(0) == 1:
        return style_logits[0]
    if blend_mode == "poe":
        log_probs = F.log_softmax(style_logits, dim=-1)
        return (weights * log_probs).sum(dim=0)
    probs = F.softmax(style_logits, dim=-1)
    mixed_probs = (weights * probs).sum(dim=0).clamp_min(1e-12)
    return torch.log(mixed_probs)


def _prepare_prompt_batch(
    prompt_tokens: Sequence[int] | torch.Tensor | None,
    *,
    style_token_id: int,
    length_token_id: int | None = None,
    profile_token_ids: Sequence[int] = (),
    tokenizer: PianoTokenizer,
    num_samples: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize prompt tokens into ``[STYLE, (LENGTH, (PROFILES...,)) ...]`` prefix layout."""
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")

    prefix_ids = [style_token_id]
    if length_token_id is not None:
        prefix_ids.append(length_token_id)
    if profile_token_ids:
        prefix_ids.extend(profile_token_ids)
    if prompt_tokens is None:
        base = torch.tensor([*prefix_ids, tokenizer.bos_id], dtype=torch.long, device=device)
        return base.unsqueeze(0).expand(num_samples, -1).clone()

    tensor = (
        prompt_tokens.to(device=device, dtype=torch.long)
        if isinstance(prompt_tokens, torch.Tensor)
        else torch.tensor(list(prompt_tokens), dtype=torch.long, device=device)
    )

    if tensor.ndim == 1:
        if tensor.numel() == 0:
            raise ValueError("prompt_tokens must contain at least 1 token")
        min_id = int(tensor.min().item())
        max_id = int(tensor.max().item())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"Prompt token IDs must be in [0, {vocab_size}), got [{min_id}, {max_id}]"
            )
        if tokenizer.is_style_token(int(tensor[0].item())):
            tensor = tensor[1:]
            if tensor.numel() == 0:
                raise ValueError("prompt_tokens must contain at least 1 token after style prefix")
        if tokenizer.has_length_tokens and tokenizer.is_length_token(int(tensor[0].item())):
            tensor = tensor[1:]
            if tensor.numel() == 0:
                raise ValueError(
                    "prompt_tokens must contain at least 1 token after length prefix"
                )
        if tokenizer.has_profile_tokens and tokenizer.is_profile_token(int(tensor[0].item())):
            num_profile_slots = len(PROFILE_GROUP_ORDER)
            if tensor.numel() <= num_profile_slots or not all(
                tokenizer.is_profile_token(int(tok))
                for tok in tensor[:num_profile_slots].tolist()
            ):
                raise ValueError(
                    f"prompt_tokens starting with a profile token must include all "
                    f"{num_profile_slots} profile tokens followed by at least 1 token"
                )
            tensor = tensor[num_profile_slots:]
        body = tensor.unsqueeze(0).expand(num_samples, -1)
    elif tensor.ndim == 2:
        batch_size, prompt_len = tensor.shape
        if batch_size == 0 or prompt_len == 0:
            raise ValueError("prompt_tokens must have non-empty batch and sequence dimensions")
        min_id = int(tensor.min().item())
        max_id = int(tensor.max().item())
        if min_id < 0 or max_id >= vocab_size:
            raise ValueError(
                f"Prompt token IDs must be in [0, {vocab_size}), got [{min_id}, {max_id}]"
            )
        if batch_size == 1 and num_samples > 1:
            body = tensor.expand(num_samples, -1)
        elif num_samples in (1, batch_size):
            body = tensor
        else:
            raise ValueError(
                f"Cannot combine prompt batch size {batch_size} with num_samples={num_samples}"
            )
        first_col = body[:, 0]
        starts_with_style = (first_col >= tokenizer.style_offset) & (
            first_col < tokenizer.note_on_offset
        )
        if bool(starts_with_style.all().item()):
            body = body[:, 1:]
            if body.size(1) == 0:
                raise ValueError("prompt_tokens must contain at least 1 token after style prefix")
        elif bool(starts_with_style.any().item()):
            raise ValueError("2D prompt_tokens must either all start with a style token or none")

        if tokenizer.has_length_tokens:
            len_col = body[:, 0]
            len_end = tokenizer.length_offset + tokenizer.config.num_lengths
            starts_with_len = (len_col >= tokenizer.length_offset) & (len_col < len_end)
            if bool(starts_with_len.all().item()):
                body = body[:, 1:]
                if body.size(1) == 0:
                    raise ValueError(
                        "prompt_tokens must contain at least 1 token after length prefix"
                    )
            elif bool(starts_with_len.any().item()):
                raise ValueError(
                    "2D prompt_tokens must either all start with a length token or none"
                )

        if tokenizer.has_profile_tokens:
            num_profile_slots = len(PROFILE_GROUP_ORDER)
            prof_start = tokenizer.profile_offset
            prof_end = prof_start + tokenizer.config.num_profile_tokens
            prof_first = body[:, 0]
            starts_with_prof = (prof_first >= prof_start) & (prof_first < prof_end)
            if bool(starts_with_prof.all().item()):
                if body.size(1) <= num_profile_slots:
                    raise ValueError(
                        "prompt_tokens must contain at least 1 token after profile prefix"
                    )
                prof_block = body[:, :num_profile_slots]
                all_prof = (prof_block >= prof_start) & (prof_block < prof_end)
                if not bool(all_prof.all().item()):
                    raise ValueError(
                        f"2D prompt_tokens starting with a profile token must include all "
                        f"{num_profile_slots} profile prefix tokens"
                    )
                body = body[:, num_profile_slots:]
            elif bool(starts_with_prof.any().item()):
                raise ValueError(
                    "2D prompt_tokens must either all start with profile tokens or none"
                )
    else:
        raise ValueError(f"Expected 1D or 2D prompt_tokens, got shape {tuple(tensor.shape)}")

    prefix = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0).expand(
        body.size(0), -1
    )
    return torch.cat([prefix, body], dim=1)


@torch.inference_mode()
def generate_tokens(
    model: PianoTransformer,
    prompt_tokens: Sequence[int] | torch.Tensor | None = None,
    config: GenerationConfig | None = None,
    *,
    num_samples: int = 1,
    device: str | torch.device | None = None,
    tokenizer: PianoTokenizer | None = None,
    style_schedule: StyleSchedule | None = None,
) -> list[list[int]]:
    """Generate one or more v3 MIDI token sequences autoregressively.

    Prefixes every sequence with ``[STYLE, (LENGTH, (PROFILES...,)) BOS, ...]``,
    supports static or time-varying multi-style schedules and batched Classifier-Free
    Guidance (unconditional branch replaces style with ``STYLE_UNCOND`` and profiles
    with ``*_UNSPEC`` while preserving ``LENGTH_*``), maintains prefix-preserving
    KV-cache sliding windows past ``max_seq_len``, masks control tokens mid-stream,
    and stops once every sequence emits ``EOS`` or reaches ``target_duration_sec``.
    """
    cfg = config or GenerationConfig()
    active_tokenizer = tokenizer if tokenizer is not None else PianoTokenizer()
    vocab_size = model.config.vocab_size
    if active_tokenizer.vocab_size != vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({active_tokenizer.vocab_size}) does not match "
            f"model vocab_size ({vocab_size}); pass the checkpoint's PianoTokenizer explicitly"
        )
    if cfg.pad_token_id >= vocab_size:
        raise ValueError(f"pad_token_id ({cfg.pad_token_id}) must be < vocab_size ({vocab_size})")
    if cfg.eos_token_id >= vocab_size:
        raise ValueError(f"eos_token_id ({cfg.eos_token_id}) must be < vocab_size ({vocab_size})")
    if active_tokenizer.bos_id >= vocab_size:
        raise ValueError(f"bos_id ({active_tokenizer.bos_id}) must be < vocab_size ({vocab_size})")
    if active_tokenizer.note_on_offset > vocab_size:
        raise ValueError(
            f"Tokenizer style token range [{active_tokenizer.style_offset}, "
            f"{active_tokenizer.note_on_offset}) exceeds model vocab_size ({vocab_size})"
        )

    has_lengths = active_tokenizer.has_length_tokens
    if has_lengths and (
        active_tokenizer.length_offset + active_tokenizer.config.num_lengths > vocab_size
    ):
        raise ValueError(f"Tokenizer length tokens exceed model vocab_size ({vocab_size})")
    if not has_lengths and cfg.length is not None:
        raise ValueError(
            "Checkpoint tokenizer does not include LENGTH_* tokens; "
            "cannot use length conditioning"
        )

    has_profiles = active_tokenizer.has_profile_tokens
    if has_profiles and (
        active_tokenizer.profile_offset + active_tokenizer.config.num_profile_tokens > vocab_size
    ):
        raise ValueError(f"Tokenizer profile tokens exceed model vocab_size ({vocab_size})")
    profile_values = cfg.profile_values()
    specified_profiles = {group: val for group, val in profile_values.items() if val is not None}
    if not has_profiles and specified_profiles:
        flags = ", ".join(f"--{group}" for group in specified_profiles)
        raise ValueError(
            "Checkpoint tokenizer does not include musical profile tokens; "
            f"cannot use profile conditioning ({flags})"
        )

    schedule = (
        style_schedule
        if style_schedule is not None
        else parse_style_schedule(
            cfg.style,
            active_tokenizer,
            style_curve=cfg.style_curve,
            style_blend=cfg.style_blend,
            target_duration_sec=cfg.target_duration_sec,
        )
    )
    style_token_ids = schedule.token_ids
    num_style_branches = len(style_token_ids)
    style_uncond_id = active_tokenizer.style_uncond_id

    length_token_id: int | None = None
    if has_lengths:
        if cfg.length is not None:
            length_token_id = active_tokenizer.length_to_token(cfg.length)
        elif cfg.target_duration_sec is not None:
            length_token_id = active_tokenizer.duration_ms_to_length_token(
                cfg.target_duration_sec * 1000.0
            )
        else:
            length_token_id = active_tokenizer.length_to_token(None)

    profile_token_ids: tuple[int, ...] = ()
    uncond_profile_ids: tuple[int, ...] = ()
    if has_profiles:
        profile_token_ids = active_tokenizer.profiles_to_tokens(profile_values)
        uncond_profile_ids = active_tokenizer.profile_unspec_tokens()

    has_active_style_cond = not (
        num_style_branches == 1 and style_token_ids[0] == style_uncond_id
    )
    has_active_profile_cond = has_profiles and (profile_token_ids != uncond_profile_ids)
    use_cfg = cfg.cfg_scale > 1.0 and (has_active_style_cond or has_active_profile_cond)

    prefix_len = active_tokenizer.prefix_length
    profile_slot_start = 1 + int(has_lengths)
    resolved_device = next(model.parameters()).device if device is None else resolve_device(device)
    sequences = _prepare_prompt_batch(
        prompt_tokens,
        style_token_id=style_token_ids[0],
        length_token_id=length_token_id,
        profile_token_ids=profile_token_ids,
        tokenizer=active_tokenizer,
        num_samples=num_samples,
        vocab_size=vocab_size,
        device=resolved_device,
    )

    note_start = active_tokenizer.note_on_offset
    note_end = active_tokenizer.duration_offset
    dur_start = active_tokenizer.duration_offset
    dur_end = active_tokenizer.velocity_offset
    vel_start = active_tokenizer.velocity_offset
    vel_end = active_tokenizer.time_shift_offset
    ts_start = active_tokenizer.time_shift_offset
    ts_end = active_tokenizer.pedal_off_id
    pedal_off_id = active_tokenizer.pedal_off_id
    pedal_on_id = active_tokenizer.pedal_on_id

    needs_silence_guard = cfg.max_silence_sec is not None
    needs_pedal_guard = cfg.max_silent_pedals is not None
    needs_silence_pedal_state = needs_silence_guard or needs_pedal_guard
    needs_elapsed_ms = (
        cfg.target_duration_sec is not None or schedule.is_dynamic or needs_silence_pedal_state
    )
    needs_ts_tracking = cfg.max_consecutive_time_shifts is not None or needs_elapsed_ms
    if needs_ts_tracking and ts_end > vocab_size:
        raise ValueError(
            f"Time-shift token range [{ts_start}, {ts_end}) exceeds "
            f"model vocab_size ({vocab_size})"
        )
    if needs_silence_pedal_state and pedal_on_id >= vocab_size:
        raise ValueError(
            f"Pedal token ID ({pedal_on_id}) exceeds model vocab_size ({vocab_size})"
        )
    consecutive_ts: torch.Tensor | None = (
        _count_trailing_time_shifts(sequences, ts_start, ts_end)
        if cfg.max_consecutive_time_shifts is not None
        else None
    )
    ts_bins_ms: torch.Tensor | None = (
        _time_shift_bins_tensor(active_tokenizer, resolved_device) if needs_elapsed_ms else None
    )
    elapsed_ms: torch.Tensor | None = (
        _compute_elapsed_ms(sequences, active_tokenizer, ts_bins_ms) if needs_elapsed_ms else None
    )
    dur_bins_ms: torch.Tensor | None = (
        _duration_bins_tensor(active_tokenizer, resolved_device)
        if needs_silence_pedal_state
        else None
    )
    default_dur_ms = int(active_tokenizer.config.default_duration_ms)
    if needs_silence_pedal_state:
        (
            max_note_end_ms,
            pending_note_onset_ms,
            silent_pedals,
            pedal_on,
            prev_is_velocity,
        ) = _init_silence_pedal_state(sequences, active_tokenizer)
    else:
        max_note_end_ms = None
        pending_note_onset_ms = None
        silent_pedals = None
        pedal_on = None
        prev_is_velocity = None
    max_silence_ms: int | None = (
        int(round(cfg.max_silence_sec * 1000.0)) if cfg.max_silence_sec is not None else None
    )
    min_ts_ms: int = int(active_tokenizer.time_shift_bins_ms[0])
    target_duration_ms = (
        cfg.target_duration_sec * 1000.0 if cfg.target_duration_sec is not None else None
    )

    forbidden_ids: list[int] = [
        cfg.pad_token_id,
        active_tokenizer.bos_id,
        *range(active_tokenizer.style_offset, active_tokenizer.note_on_offset),
    ]
    if has_lengths:
        forbidden_ids.extend(
            range(
                active_tokenizer.length_offset,
                active_tokenizer.length_offset + active_tokenizer.config.num_lengths,
            )
        )
    if has_profiles:
        forbidden_ids.extend(
            range(
                active_tokenizer.profile_offset,
                active_tokenizer.profile_offset + active_tokenizer.config.num_profile_tokens,
            )
        )
    base_forbidden = tuple(dict.fromkeys(forbidden_ids))
    forbidden_with_eos = (*base_forbidden, cfg.eos_token_id)

    generator: torch.Generator | None = None
    if cfg.seed is not None:
        generator = torch.Generator(device=resolved_device)
        generator.manual_seed(cfg.seed)

    batch_size = sequences.size(0)
    max_seq_len = model.config.max_seq_len
    if max_seq_len <= prefix_len:
        raise ValueError(
            f"Model max_seq_len ({max_seq_len}) must be > tokenizer prefix_length ({prefix_len})"
        )
    window_keep_len = min(max_seq_len, max(prefix_len + 1, max_seq_len // 2))
    tail_start = max(prefix_len, sequences.size(1) - (max_seq_len - prefix_len))
    finished = torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
    end_lengths = torch.full((batch_size,), -1, dtype=torch.long, device=resolved_device)

    active_cfg = use_cfg
    static_weights_tensor: torch.Tensor | None = (
        torch.tensor(schedule.keyframes[0].weights, dtype=torch.float32, device=resolved_device)
        .view(num_style_branches, 1, 1)
        .expand(num_style_branches, batch_size, 1)
        if (num_style_branches > 1 and not schedule.is_dynamic)
        else None
    )
    kv_cache: KVCache | None = None
    cached_seq_len = 0

    was_training = model.training
    model.eval()
    try:
        for step in range(cfg.max_new_tokens):
            if active_cfg and cfg.cfg_max_tokens is not None and step >= cfg.cfg_max_tokens:
                active_cfg = False
                if kv_cache is not None:
                    keep_rows = num_style_branches * batch_size
                    kv_cache.truncate_batch(keep_rows)

            branch_style_ids = (
                (*style_token_ids, style_uncond_id) if active_cfg else style_token_ids
            )
            num_branches = len(branch_style_ids)
            uncond_branch_index = num_style_branches if active_cfg else None

            window_len = prefix_len + (sequences.size(1) - tail_start)
            if window_len > max_seq_len:
                tail_start = sequences.size(1) - max(0, window_keep_len - prefix_len)
                kv_cache = None

            if cfg.use_cache:
                if kv_cache is None:
                    context = _build_context_window(sequences, tail_start, prefix_len)
                    model_input = _build_branch_batch(
                        context,
                        branch_style_ids,
                        uncond_branch_index=uncond_branch_index,
                        uncond_profile_ids=uncond_profile_ids,
                        profile_slot_start=profile_slot_start,
                    )
                    logits, _, kv_cache = model(model_input, use_cache=True)
                else:
                    new_tokens = sequences[:, cached_seq_len:]
                    model_input = (
                        new_tokens.repeat(num_branches, 1) if num_branches > 1 else new_tokens
                    )
                    logits, _, kv_cache = model(model_input, kv_cache=kv_cache, use_cache=True)
                cached_seq_len = sequences.size(1)
            else:
                context = _build_context_window(sequences, tail_start, prefix_len)
                model_input = _build_branch_batch(
                    context,
                    branch_style_ids,
                    uncond_branch_index=uncond_branch_index,
                    uncond_profile_ids=uncond_profile_ids,
                    profile_slot_start=profile_slot_start,
                )
                logits, _ = model(model_input)

            last_logits = logits[:, -1, :]
            if num_branches == 1:
                next_logits = last_logits.float()
            else:
                branch_logits = last_logits.float().view(num_branches, batch_size, vocab_size)
                style_logits = branch_logits[:num_style_branches]
                if num_style_branches == 1:
                    blended_logits = style_logits[0]
                else:
                    if static_weights_tensor is not None:
                        step_weights = static_weights_tensor
                    else:
                        assert elapsed_ms is not None
                        per_sample = [
                            schedule.weights_at(ms / 1000.0, tokenizer=active_tokenizer)
                            for ms in elapsed_ms.tolist()
                        ]
                        step_weights = (
                            torch.tensor(per_sample, dtype=torch.float32, device=resolved_device)
                            .transpose(0, 1)
                            .unsqueeze(-1)
                        )
                    blended_logits = _blend_style_logits(
                        style_logits, step_weights, schedule.blend_mode
                    )
                if active_cfg:
                    step_cfg_scale = (
                        1.0 + (cfg.cfg_scale - 1.0) * (1.0 - step / float(cfg.cfg_max_tokens))
                        if cfg.cfg_max_tokens is not None
                        else cfg.cfg_scale
                    )
                    uncond_logits = branch_logits[num_style_branches]
                    if num_style_branches > 1:
                        uncond_logits = F.log_softmax(uncond_logits, dim=-1)
                    next_logits = uncond_logits + step_cfg_scale * (blended_logits - uncond_logits)
                else:
                    next_logits = blended_logits

            if cfg.repetition_penalty > 1.0:
                recent = sequences[:, -cfg.repetition_window :]
                next_logits = apply_repetition_penalty(next_logits, recent, cfg.repetition_penalty)

            if cfg.dry_multiplier > 0.0:
                dry_recent = sequences[:, -cfg.dry_penalty_last_n :]
                note_on_range = (
                    (active_tokenizer.note_on_offset, active_tokenizer.duration_offset)
                    if active_tokenizer.duration_offset <= model.config.vocab_size
                    else None
                )
                next_logits = apply_dry_penalty(
                    next_logits,
                    dry_recent,
                    multiplier=cfg.dry_multiplier,
                    base=cfg.dry_base,
                    allowed_length=cfg.dry_allowed_length,
                    note_on_range=note_on_range,
                    exempt_token_ids=(cfg.eos_token_id, cfg.pad_token_id),
                )

            if consecutive_ts is not None:
                assert cfg.max_consecutive_time_shifts is not None
                blocked_rows = consecutive_ts >= cfg.max_consecutive_time_shifts
                next_logits = next_logits.clone()
                next_logits[:, ts_start:ts_end] = next_logits[:, ts_start:ts_end].masked_fill(
                    blocked_rows.unsqueeze(1), float("-inf")
                )

            if needs_silence_pedal_state:
                assert elapsed_ms is not None
                assert ts_bins_ms is not None
                assert max_note_end_ms is not None
                assert pending_note_onset_ms is not None
                assert silent_pedals is not None
                assert pedal_on is not None
                assert prev_is_velocity is not None
                next_logits = next_logits.clone()
                # Suppress v3 no-op / chatter tokens that cannot advance musical state:
                # redundant same-state pedals, dangling DURATIONs, and back-to-back VELOCITYs.
                next_logits[:, pedal_on_id] = next_logits[:, pedal_on_id].masked_fill(
                    pedal_on, float("-inf")
                )
                next_logits[:, pedal_off_id] = next_logits[:, pedal_off_id].masked_fill(
                    ~pedal_on, float("-inf")
                )
                no_pending_note = pending_note_onset_ms < 0
                next_logits[:, dur_start:dur_end] = next_logits[:, dur_start:dur_end].masked_fill(
                    no_pending_note.unsqueeze(1), float("-inf")
                )
                next_logits[:, vel_start:vel_end] = next_logits[:, vel_start:vel_end].masked_fill(
                    prev_is_velocity.unsqueeze(1), float("-inf")
                )
                if cfg.max_silent_pedals is not None:
                    pedal_capped = silent_pedals >= cfg.max_silent_pedals
                    next_logits[:, pedal_off_id : pedal_on_id + 1] = next_logits[
                        :, pedal_off_id : pedal_on_id + 1
                    ].masked_fill(pedal_capped.unsqueeze(1), float("-inf"))
                if max_silence_ms is not None:
                    effective_end_ms = torch.where(
                        pending_note_onset_ms >= 0,
                        torch.maximum(max_note_end_ms, pending_note_onset_ms + default_dur_ms),
                        max_note_end_ms,
                    )
                    projected_silence = (
                        elapsed_ms.unsqueeze(1)
                        + ts_bins_ms.unsqueeze(0)
                        - effective_end_ms.unsqueeze(1)
                    )
                    ts_overflow = projected_silence > max_silence_ms
                    next_logits[:, ts_start:ts_end] = next_logits[:, ts_start:ts_end].masked_fill(
                        ts_overflow, float("-inf")
                    )
                    silence_blocked = (
                        (elapsed_ms + min_ts_ms - effective_end_ms) > max_silence_ms
                    ) & no_pending_note
                    if bool(silence_blocked.any().item()):
                        next_logits[:, pedal_off_id : pedal_on_id + 1] = next_logits[
                            :, pedal_off_id : pedal_on_id + 1
                        ].masked_fill(silence_blocked.unsqueeze(1), float("-inf"))

            forbidden = (
                forbidden_with_eos
                if (not cfg.allow_eos or step < cfg.min_new_tokens)
                else base_forbidden
            )

            next_tokens = sample_next_token(
                next_logits,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                forbidden_token_ids=forbidden,
                generator=generator,
            )
            next_tokens = torch.where(finished.unsqueeze(1), cfg.pad_token_id, next_tokens)
            sequences = torch.cat([sequences, next_tokens], dim=1)

            if consecutive_ts is not None or elapsed_ms is not None or needs_silence_pedal_state:
                sampled_ids = next_tokens.squeeze(1)
                is_ts = (sampled_ids >= ts_start) & (sampled_ids < ts_end)
                if consecutive_ts is not None:
                    consecutive_ts = torch.where(
                        is_ts, consecutive_ts + 1, torch.zeros_like(consecutive_ts)
                    )
                if elapsed_ms is not None:
                    assert ts_bins_ms is not None
                    bin_indices = (sampled_ids - ts_start).clamp(0, ts_bins_ms.numel() - 1)
                    elapsed_ms = elapsed_ms + torch.where(is_ts, ts_bins_ms[bin_indices], 0)
                if needs_silence_pedal_state:
                    assert elapsed_ms is not None
                    assert dur_bins_ms is not None
                    assert max_note_end_ms is not None
                    assert pending_note_onset_ms is not None
                    assert silent_pedals is not None
                    assert pedal_on is not None
                    assert prev_is_velocity is not None
                    is_dur = (sampled_ids >= dur_start) & (sampled_ids < dur_end)
                    has_pending = pending_note_onset_ms >= 0
                    dur_idx = (sampled_ids - dur_start).clamp(0, dur_bins_ms.numel() - 1)
                    resolved_dur = torch.where(is_dur, dur_bins_ms[dur_idx], default_dur_ms)
                    candidate_end = pending_note_onset_ms + resolved_dur
                    max_note_end_ms = torch.where(
                        has_pending, torch.maximum(max_note_end_ms, candidate_end), max_note_end_ms
                    )
                    pending_note_onset_ms = torch.where(
                        has_pending,
                        torch.full_like(pending_note_onset_ms, -1),
                        pending_note_onset_ms,
                    )
                    is_note_on = (sampled_ids >= note_start) & (sampled_ids < note_end)
                    pending_note_onset_ms = torch.where(
                        is_note_on, elapsed_ms, pending_note_onset_ms
                    )
                    max_note_end_ms = torch.where(
                        is_note_on, torch.maximum(max_note_end_ms, elapsed_ms), max_note_end_ms
                    )
                    silent_pedals = torch.where(
                        is_note_on, torch.zeros_like(silent_pedals), silent_pedals
                    )
                    turned_on = (sampled_ids == pedal_on_id) & (~pedal_on)
                    turned_off = (sampled_ids == pedal_off_id) & pedal_on
                    pedal_on = torch.where(
                        turned_on,
                        torch.ones_like(pedal_on),
                        torch.where(turned_off, torch.zeros_like(pedal_on), pedal_on),
                    )
                    silent_pedals = silent_pedals + (turned_on | turned_off).to(dtype=torch.long)
                    prev_is_velocity = (sampled_ids >= vel_start) & (sampled_ids < vel_end)

            reached_eos = (
                (next_tokens.squeeze(1) == cfg.eos_token_id)
                if cfg.allow_eos
                else torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
            )
            reached_target_duration = (
                (elapsed_ms >= target_duration_ms) & (step + 1 >= cfg.min_new_tokens)
                if (elapsed_ms is not None and target_duration_ms is not None)
                else torch.zeros(batch_size, dtype=torch.bool, device=resolved_device)
            )
            newly_finished = (~finished) & (reached_eos | reached_target_duration)
            if bool(newly_finished.any().item()):
                end_lengths = torch.where(newly_finished, sequences.size(1), end_lengths)
                finished = finished | newly_finished
            if bool(finished.all().item()):
                break
    finally:
        if was_training:
            model.train()

    results: list[list[int]] = []
    for idx in range(batch_size):
        end_len = int(end_lengths[idx].item())
        seq_tensor = sequences[idx, :end_len] if end_len >= 0 else sequences[idx]
        results.append(seq_tensor.tolist())
    return results

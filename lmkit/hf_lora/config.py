"""Training configuration: one frozen value object, validated at construction."""
from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass
from pathlib import Path

GEMMA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


@dataclass(frozen=True)
class TrainConfig:
    model: str
    data: str                      # tokens.bin + meta.json, a masked-blocks set (mask.bin), or a .jsonl of chat records
    out_dir: str
    seq_len: int = 4096
    batch_size: int = 1            # blocks per rank per micro step
    accum: int = 1                 # micro steps per optimizer step
    rank: int = 64
    alpha: int | None = None       # default 2 * rank
    lora_dropout: float = 0.0
    target_modules: str | tuple[str, ...] = GEMMA_TARGETS
    lr: float = 1e-4
    min_lr: float = 0.0
    warmup_steps: int = 0
    decay_frac: float = 0.0
    max_steps: int = 1000
    weight_decay: float = 0.0
    clip: float = 1.0
    seed: int = 0
    attn: str = "sdpa"             # any HF attn_implementation, or "fast"
    compile: bool = False
    grad_ckpt: bool = True
    dtype: str = "bfloat16"
    adapter_dtype: str = "bfloat16"
    loss_chunk: int = 512
    save_every: int = 100
    log_every: int = 10
    check_steps: int = 100         # loss-descent check over the first steps; 0 turns it off
    min_drop: float = 0.001        # required relative fall of the loss on a fixed batch

    def __post_init__(self):
        positive = ("seq_len", "batch_size", "accum", "rank", "max_steps", "save_every", "log_every", "loss_chunk")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.dtype not in ("bfloat16", "float32") or self.adapter_dtype not in ("bfloat16", "float32"):
            raise ValueError("dtype and adapter_dtype must be bfloat16 or float32")
        if not 0 <= self.decay_frac <= 1:
            raise ValueError("decay_frac must be in [0, 1]")
        if self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps exceeds max_steps")
        if self.check_steps < 0 or self.check_steps > self.max_steps:
            raise ValueError("check_steps must be between 0 and max_steps")
        if self.lr <= 0 or self.clip <= 0:
            raise ValueError("lr and clip must be positive")

    @property
    def lora_alpha(self) -> int:
        return self.alpha if self.alpha is not None else 2 * self.rank

    @classmethod
    def from_toml(cls, path: str | Path, **overrides) -> "TrainConfig":
        raw = tomllib.load(open(path, "rb"))
        raw.update(overrides)
        unknown = set(raw) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        if isinstance(raw.get("target_modules"), list):
            raw["target_modules"] = tuple(raw["target_modules"])
        return cls(**raw)

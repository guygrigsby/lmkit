"""Adapter-only checkpoints: adapter weights, optimizer state, step and RNG, written atomically.

Layout under the run directory: `step_0000100/` per checkpoint and `final/` plus `DONE` (the
step reached) once a run finishes. A directory is only ever renamed into place when complete.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file

KEEP = 2


def _complete(p: Path) -> bool:
    return p.is_dir() and (p / "train_state.pt").exists() and (p / "adapter_model.safetensors").exists()


def latest(run_dir: Path) -> Path | None:
    done = sorted(p for p in Path(run_dir).glob("step_*") if _complete(p))
    return done[-1] if done else None


def save(model, opt, step: int, run_dir: Path, name: str | None = None) -> Path:
    run_dir = Path(run_dir)
    name = name or f"step_{step:07d}"
    tmp = run_dir / f".tmp_{name}"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict() if opt is not None else None, "step": step,
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
               tmp / "train_state.pt")
    final = run_dir / name
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    if name.startswith("step_"):
        for old in sorted(p for p in run_dir.glob("step_*") if _complete(p))[:-KEEP]:
            shutil.rmtree(old, ignore_errors=True)
    return final


def load(model, opt, path: Path) -> int:
    """Restore adapter, optimizer and RNG from a checkpoint directory; returns its step."""
    res = set_peft_model_state_dict(model, load_file(Path(path) / "adapter_model.safetensors"))
    if res is not None and getattr(res, "unexpected_keys", None):
        raise ValueError(f"checkpoint has keys the model does not: {res.unexpected_keys[:3]}")
    state = torch.load(Path(path) / "train_state.pt", weights_only=False)
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng_cpu"])
    if state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng_cuda"])
    return state["step"]

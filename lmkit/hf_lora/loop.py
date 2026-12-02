"""The training loop: accumulate, sync, clip, step, log, checkpoint, check that loss falls."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from lmkit import distributed
from lmkit.hf_lora import checkpoint, model as M
from lmkit.hf_lora.config import TrainConfig
from lmkit.hf_lora.data import Batches, ChatBlocks, MaskedBlocks, TokenShards
from lmkit.training import get_lr


class DescentError(RuntimeError):
    """Loss did not fall over the first steps: bf16 adapters can silently fail to learn."""


def make_source(cfg: TrainConfig, tok=None):
    p = Path(cfg.data)
    if p.is_dir():
        return MaskedBlocks(p, cfg.seq_len) if (p / "mask.bin").exists() else TokenShards(p, cfg.seq_len)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(cfg.model)
    return ChatBlocks(p, tok, cfg.seq_len, tok.pad_token_id if tok.pad_token_id is not None else 0)


def _info(run: Path, **facts) -> None:
    """Facts about the run that are not a metric series, merged into run_info.json: what was trained and on what,
    and the fixed-batch loss before and after the check steps."""
    path = run / "run_info.json"
    json.dump({**(json.load(open(path)) if path.exists() else {}), **facts}, open(path, "w"))


def check_descent(first: float, last: float, cfg: TrainConfig) -> None:
    """`first` and `last` are the loss on the same fixed batch before training and at the check step,
    so data noise cannot hide or fake learning."""
    if not last < first * (1 - cfg.min_drop):
        raise DescentError(f"loss on a fixed batch did not fall over {cfg.check_steps} steps: "
                           f"{first:.4f} -> {last:.4f} (required drop {cfg.min_drop:.1%})")


def train(cfg: TrainConfig, *, tok=None, device: torch.device | None = None) -> dict:
    d = distributed.init()
    device = device or (torch.device("cuda", d.local_rank) if torch.cuda.is_available() else torch.device("cpu"))
    run = Path(cfg.out_dir)
    run.mkdir(parents=True, exist_ok=True)
    done = run / "DONE"
    if done.exists() and int(done.read_text()) >= cfg.max_steps:
        return {"step": int(done.read_text()), "skipped": True}

    torch.manual_seed(cfg.seed)  # LoRA A is random: every run, and every rank, starts from the same adapter
    model, params = M.build(cfg, device)
    d.broadcast_params(model)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = 0
    if (ck := checkpoint.latest(run)) is not None:
        start = checkpoint.load(model, opt, ck)
    batches = Batches(make_source(cfg, tok), cfg.seed, d.world, d.rank, cfg.batch_size)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16) if (
        device.type == "cuda" and cfg.adapter_dtype == "float32") else torch.autocast("cpu", enabled=False)

    def probe_loss() -> float:
        ids, labels = (t.to(device) for t in batches.get(0))
        with torch.no_grad(), autocast:
            return M.loss(model, ids, labels, cfg.loss_chunk).item()

    probe0 = probe_loss() if cfg.check_steps and start == 0 else None
    if d.is_main and start == 0:
        import peft, transformers
        _info(run, trainable_params=sum(p.numel() for p in params), torch=torch.__version__,
              transformers=transformers.__version__, peft=peft.__version__,
              device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    log = open(run / "metrics.jsonl", "a") if d.is_main else None
    t0, tokens, last = time.time(), 0, float("nan")
    for step in range(start + 1, cfg.max_steps + 1):
        lr = get_lr(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        total = 0.0
        for micro in range(cfg.accum):
            ids, labels = (t.to(device) for t in batches.get((step - 1) * cfg.accum + micro))
            with autocast:
                loss = M.loss(model, ids, labels, cfg.loss_chunk)
            (loss / cfg.accum).backward()
            total += loss.item() / cfg.accum
            tokens += ids.numel() * d.world
        d.sync_grads(params)
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        last = d.mean([total], device)[0]
        if d.is_main and (step % cfg.log_every == 0 or step == cfg.max_steps):
            dt = time.time() - t0
            rec = {"step": step, "loss": round(last, 4), "lr": lr, "tok_s": int(tokens / max(dt, 1e-9))}
            if device.type == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 2**30, 1)
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t0, tokens = time.time(), 0
        if step % cfg.save_every == 0 and step < cfg.max_steps:
            if d.is_main:
                checkpoint.save(model, opt, step, run)
            d.barrier()
        if cfg.check_steps and start == 0 and step == cfg.check_steps:
            probe1 = probe_loss()
            if d.is_main:
                _info(run, probe_first=probe0, probe_last=probe1, probe_steps=cfg.check_steps)
            try:
                check_descent(probe0, probe1, cfg)
            except DescentError:
                if d.is_main:
                    checkpoint.save(model, opt, step, run)  # keep the evidence
                raise
    if d.is_main:
        checkpoint.save(model, opt, cfg.max_steps, run)
        checkpoint.save(model, None, cfg.max_steps, run, name="final")
        done.write_text(str(cfg.max_steps))
    d.barrier()
    return {"step": cfg.max_steps, "loss": last, "skipped": False}

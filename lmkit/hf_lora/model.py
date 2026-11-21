"""Load a causal LM, wrap it in LoRA, and compute the training loss without full-vocab logits."""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

from lmkit.hf_lora import attention
from lmkit.hf_lora.config import TrainConfig
from lmkit.hf_lora.data import IGNORE

DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}


def load_base(path: str, dtype: str, attn: str = "sdpa"):
    if attn == "fast":
        attention.register()
    return AutoModelForCausalLM.from_pretrained(os.path.expanduser(path), dtype=DTYPES[dtype],
                                                attn_implementation=attn)


def decoder_layers(inner):
    """The decoder layer list: Gemma 4 nests it under language_model, Llama-style models do not."""
    m = inner.model
    return (m.language_model if hasattr(m, "language_model") else m).layers


def build(cfg: TrainConfig, device: torch.device):
    """Returns (peft model, trainable params). Adapters are trained in `cfg.adapter_dtype`;
    bf16 adapters skip autocast casts and halve optimizer memory."""
    model = load_base(cfg.model, cfg.dtype, cfg.attn).to(device)
    model.train()
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=cfg.rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
                      target_modules=list(cfg.target_modules) if isinstance(cfg.target_modules, tuple)
                      else cfg.target_modules)
    model = get_peft_model(model, lcfg, autocast_adapter_dtype=False)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError(f"target_modules {cfg.target_modules!r} matched no modules")
    for p in params:
        p.data = p.data.to(DTYPES[cfg.adapter_dtype])
    if cfg.compile:
        for layer in decoder_layers(model.get_base_model()):
            layer.compile()  # in place: replacing the layer with torch.compile(layer) renames its parameters
    return model, params


def loss(model, ids: torch.Tensor, labels: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """Mean next-token cross entropy over positions whose label is not IGNORE. The hidden states go
    through the output head in checkpointed chunks, so logits (262k wide for Gemma) never exist for
    the whole sequence at once."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    cap = getattr(inner.config.get_text_config(), "final_logit_softcapping", None)

    def ce(h, y):
        logits = inner.lm_head(h).float()
        if cap:
            logits = cap * torch.tanh(logits / cap)
        return F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="sum")

    h = inner.model(input_ids=ids).last_hidden_state[:, :-1]
    h = h.reshape(-1, h.size(-1))
    y = labels[:, 1:].reshape(-1)
    total = sum(checkpoint(ce, h[i:i + chunk], y[i:i + chunk], use_reentrant=False) for i in range(0, h.size(0), chunk))
    return total / (y != IGNORE).sum().clamp(min=1)

"""Load a causal LM, wrap it in LoRA, and compute the training loss without full-vocab logits."""
from __future__ import annotations

import os
import re

import torch
import torch.nn.functional as F
import transformers.integrations.moe as moe
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import ParamWrapper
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


def _no_weight_grad_kernel(can_use):
    """torch 2.8's `_grouped_mm` backward for the weight gradient ran one 1024-token step of Gemma 4 26B-A4B for
    over 20 minutes on an H100, and an expert adapter makes the 3D expert weight require grad. Calls that will take
    that gradient go to transformers' per-expert fallback; frozen weights and no-grad calls keep the kernel.
    Idempotent."""
    if getattr(can_use, "_lmkit", False):
        return can_use

    def wrapped(input, weight, offs):
        if weight.requires_grad and torch.is_grad_enabled():
            return False
        return can_use(input, weight, offs)

    wrapped._lmkit = True
    return wrapped


def lora_config(cfg: TrainConfig) -> LoraConfig:
    """Adapters on the linear `target_modules` at `rank`, and on `target_parameters` (fused expert tensors) at
    `expert_rank`. Every path that puts an adapter on experts builds its config here, so the gradient-kernel
    guard is installed here."""
    targets = list(cfg.target_modules) if isinstance(cfg.target_modules, tuple) else cfg.target_modules
    targets = targets or None  # no linear targets: expert adapters alone
    if not cfg.target_parameters:
        return LoraConfig(r=cfg.rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, task_type="CAUSAL_LM",
                          target_modules=targets)
    moe._can_use_grouped_mm = _no_weight_grad_kernel(moe._can_use_grouped_mm)
    alpha = cfg.expert_alpha if cfg.expert_alpha is not None else 2 * cfg.expert_rank
    patterns = [re.escape(p) for p in cfg.target_parameters]
    return LoraConfig(r=cfg.rank, lora_alpha=cfg.lora_alpha, task_type="CAUSAL_LM", target_modules=targets,
                      target_parameters=list(cfg.target_parameters),
                      rank_pattern={k: cfg.expert_rank for k in patterns}, alpha_pattern={k: alpha for k in patterns})


def expert_adapters(model) -> dict[str, list[torch.nn.Parameter]]:
    """Trainable adapter params per adapted expert parameter, keyed by the parameter's own name. peft names the
    adapter after the module (`experts.lora_A`), so the name comes from the wrapper."""
    out: dict[str, list[torch.nn.Parameter]] = {}
    for module in model.modules():
        if isinstance(module, ParamWrapper):
            mine = [p for d in (module.lora_A, module.lora_B) for p in d.parameters() if p.requires_grad]
            out.setdefault(module.parameter_name, []).extend(mine)
    return out


def check_adapters(model, cfg: TrainConfig) -> None:
    """peft wraps nothing silently when a pattern misses: raise unless the linear targets matched a module and
    every named expert parameter carries an adapter."""
    wrapped = {n.rsplit(".lora_", 1)[0] for n, p in model.named_parameters() if p.requires_grad and ".lora_" in n}
    linear = [n for n in wrapped if not n.endswith("experts") and not n.endswith("experts.base_layer")]
    if cfg.target_modules and not linear:
        raise ValueError(f"target_modules {cfg.target_modules!r} matched no modules")
    adapted = expert_adapters(model)
    if not wrapped:
        raise ValueError("no target_modules and no target_parameters: nothing to train")
    missing = [p for p in cfg.target_parameters if not adapted.get(p.rsplit(".", 1)[-1])]
    if missing:
        raise ValueError(f"no adapter on expert parameters {missing}")


def build(cfg: TrainConfig, device: torch.device):
    """Returns (peft model, trainable params). Adapters are trained in `cfg.adapter_dtype`;
    bf16 adapters skip autocast casts and halve optimizer memory."""
    model = load_base(cfg.model, cfg.dtype, cfg.attn).to(device)
    model.train()
    if cfg.grad_ckpt:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, lora_config(cfg), autocast_adapter_dtype=False)
    check_adapters(model, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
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

    h = inner.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]  # no generation cache in training
    h = h.reshape(-1, h.size(-1))
    y = labels[:, 1:].reshape(-1)
    total = sum(checkpoint(ce, h[i:i + chunk], y[i:i + chunk], use_reentrant=False) for i in range(0, h.size(0), chunk))
    return total / (y != IGNORE).sum().clamp(min=1)

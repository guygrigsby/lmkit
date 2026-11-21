"""The "fast" attention route, registered under that name for `attn_implementation="fast"`.

Layers with head_dim <= 256 whose window covers the whole sequence are plain causal attention, so
they take torch's fused flash kernel instead of the masked memory-efficient one (about 6x faster
per layer on H100). Longer sequences use flash-attn's sliding window when installed. Everything
else (Gemma's head_dim 512 global layers) stays on sdpa.
"""
from __future__ import annotations

import torch.nn.functional as F

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        flash_attn_func = None
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

    def fast_attention(module, q, k, v, attention_mask, dropout=0.0, scaling=None,
                       is_causal=None, sliding_window=None, **kw):
        if q.shape[-1] <= 256 and (sliding_window is None or q.shape[2] <= sliding_window):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling,
                                               enable_gqa=q.shape[1] != k.shape[1])
            return o.transpose(1, 2).contiguous(), None
        if q.shape[-1] <= 256 and flash_attn_func is not None:
            o = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), softmax_scale=scaling,
                                causal=True, window_size=(sliding_window - 1, 0))
            return o, None
        return sdpa_attention_forward(module, q, k, v, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, sliding_window=sliding_window, **kw)

    AttentionInterface.register("fast", fast_attention)
    AttentionMaskInterface.register("fast", sdpa_mask)
    _registered = True

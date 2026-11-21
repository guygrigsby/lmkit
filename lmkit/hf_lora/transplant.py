"""Apply an adapter trained on one checkpoint (the base) to another with the same architecture
(the instruct model), writing merged weights: instruct + delta, the ADR 0001 transplant."""
from __future__ import annotations

import json
import os
from pathlib import Path

from peft import PeftModel
from safetensors import safe_open

from lmkit.hf_lora import model as M


def check_compatible(adapter_dir: Path, target) -> None:
    """Every adapted module must exist in `target` with the shapes the adapter was trained against."""
    with safe_open(Path(adapter_dir) / "adapter_model.safetensors", "pt") as f:
        shapes = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    for key, shape in shapes.items():
        if ".lora_A." not in key:
            continue
        name = key.removeprefix("base_model.model.").split(".lora_A.")[0]
        try:
            weight = target.get_submodule(name).weight
        except AttributeError as e:
            raise ValueError(f"target has no module {name!r}: not the same architecture") from e
        b_shape = shapes[key.replace(".lora_A.", ".lora_B.")]
        if (b_shape[0], shape[1]) != tuple(weight.shape):
            raise ValueError(f"{name}: adapter expects {(b_shape[0], shape[1])}, target weight is {tuple(weight.shape)}")


def transplant(adapter_dir: str, target: str, out_dir: str, dtype: str = "bfloat16") -> Path:
    model = M.load_base(target, dtype)
    check_compatible(Path(adapter_dir), model)
    merged = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    out = Path(out_dir)
    merged.save_pretrained(out)
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(os.path.expanduser(target)).save_pretrained(out)
    json.dump({"adapter": str(adapter_dir), "target": target}, open(out / "transplant.json", "w"))
    return out

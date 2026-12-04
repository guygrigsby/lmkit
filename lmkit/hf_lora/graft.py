"""Write an adapter's deltas into a copy of the original checkpoint files.

For a checkpoint whose files hold more than the trained class loads, under other names: Qwen3.6-35B-A3B ships
`model.language_model.*` beside a vision tower and an MTP head, the text class trains `model.*`. A model merged
through that class and saved has lost both, and converters that expect the original layout refuse it. Here every
tensor the adapter does not touch is copied byte for byte and one shard is in memory at a time, so no GPU and no
load of the whole model.

The deltas are peft's: B·A·alpha/r on a linear weight, and on a fused expert tensor of shape (experts, out, in) the
same per expert, with A stacked (experts·r, in) and B (out, experts·r). tests/test_hf_lora_graft.py holds this
against peft's own merge."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _alpha(cfg: dict, name: str) -> float:
    hits = [v for k, v in (cfg.get("alpha_pattern") or {}).items() if re.search(rf"(?:^|\.){k}$", name)]
    return hits[0] if hits else cfg["lora_alpha"]


def _where(name: str, shapes: dict) -> str:
    """The checkpoint's key for the trained class's `name`: the same, or under `language_model`."""
    hits = [k for k in (name, name.replace("model.", "model.language_model.", 1)) if k in shapes]
    if len(hits) != 1:
        raise ValueError(f"{name}: {len(hits)} tensors in the checkpoint answer to it")
    return hits[0]


def plan(adapter: dict, cfg: dict, shapes: dict) -> dict[str, tuple]:
    """checkpoint key -> (A, B, alpha, experts) for every adapted tensor. Raises when an adapter pair has no tensor
    of its shape in the checkpoint, or two pairs claim one tensor."""
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise ValueError("graft handles plain LoRA scaling only")
    out: dict[str, tuple] = {}
    for key, a in adapter.items():
        if ".lora_A." not in key:
            continue
        b = adapter[key.replace(".lora_A.", ".lora_B.")]
        module = key.removeprefix("base_model.model.").split(".lora_A.")[0]
        while module.endswith(".base_layer"):  # a second adapter on the same module wraps the first
            module = module.removesuffix(".base_layer")
        want = (b.shape[0], a.shape[1])
        if (lin := f"{module}.weight") in shapes or lin.replace("model.", "model.language_model.", 1) in shapes:
            at, experts, name = _where(lin, shapes), 1, module
            if tuple(shapes[at]) != want:
                raise ValueError(f"{module}: adapter is for {want}, the checkpoint holds {tuple(shapes[at])}")
        else:  # a fused parameter of the module: found by shape
            root = _where_module(module, shapes)
            hits = [k for k, s in shapes.items() if k.startswith(root + ".") and "." not in k[len(root) + 1:]
                    and len(s) == 3 and tuple(s[1:]) == want and a.shape[0] % s[0] == 0]
            if len(hits) != 1:
                raise ValueError(f"{module}: {len(hits)} tensors of shape (experts, {want[0]}, {want[1]}) in the checkpoint")
            at, experts, name = hits[0], shapes[hits[0]][0], f"{module}.{hits[0].rsplit('.', 1)[1]}"
        if at in out:
            raise ValueError(f"{at}: two adapters claim it")
        out[at] = (a, b, _alpha(cfg, name), experts)
    return out


def _where_module(module: str, shapes: dict) -> str:
    hits = {r for r in (module, module.replace("model.", "model.language_model.", 1))
            if any(k.startswith(r + ".") for k in shapes)}
    if len(hits) != 1:
        raise ValueError(f"{module}: {len(hits)} modules in the checkpoint answer to it")
    return hits.pop()


def merged(w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, alpha: float, experts: int) -> torch.Tensor:
    a, b = a.float(), b.float()
    r = a.shape[0] // experts
    if experts == 1:
        delta = b @ a
    else:
        delta = torch.einsum("ore,eri->eoi", b.reshape(b.shape[0], r, experts), a.reshape(experts, r, a.shape[1]))
    out = w.float() + delta * (alpha / r)
    if not torch.isfinite(out).all():
        raise ValueError("merged weight is not finite")
    return out.to(w.dtype)


def graft(adapter_dir: str, checkpoint: str, out_dir: str) -> dict:
    src, out = Path(checkpoint), Path(out_dir)
    if out.exists():
        raise FileExistsError(out)
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    adapter = load_file(Path(adapter_dir) / "adapter_model.safetensors")
    shards = sorted(src.glob("*.safetensors"))
    shapes, home = {}, {}
    for f in shards:
        with safe_open(f, "pt") as s:
            for k in s.keys():
                shapes[k], home[k] = tuple(s.get_slice(k).get_shape()), f
    todo = plan(adapter, cfg, shapes)  # every refusal happens before anything is written
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    touched = {home[k] for k in todo}
    for f in sorted(src.iterdir()):
        if f in touched:
            with safe_open(f, "pt") as s:
                meta = s.metadata()
            sd = load_file(f)
            for k in [k for k in todo if home[k] == f]:
                sd[k] = merged(sd[k], *todo[k])
            save_file(sd, tmp / f.name, metadata=meta)
        elif f.is_file():
            shutil.copy2(f, tmp / f.name)
    report = {"adapter": str(adapter_dir), "checkpoint": str(checkpoint), "linear": sum(t[3] == 1 for t in todo.values()),
              "experts": sum(t[3] > 1 for t in todo.values()), "shards_rewritten": len(touched), "shards": len(shards)}
    (tmp / "graft.json").write_text(json.dumps(report))
    tmp.rename(out)
    return report

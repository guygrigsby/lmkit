"""graft: an adapter's deltas written into a copy of the original checkpoint files, whose tensor names are not the
ones the trained class uses and which hold tensors that class never loads (Qwen3.6: vision tower, MTP head)."""
import json

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from lmkit.hf_lora import model as M
from lmkit.hf_lora.graft import graft
from test_hf_lora_moe import batch, config, tiny


def original_layout(tmp_path, path):
    """The tiny model's weights as a multimodal checkpoint ships them: under language_model, in two shards, beside a
    vision tensor and an MTP head with its own experts."""
    sd = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).state_dict()  # fused expert tensors, as shipped
    named = {("model.language_model." + k[6:] if k.startswith("model.") else k): v.contiguous() for k, v in sd.items()}
    extra = {"model.visual.pos_embed": torch.randn(3, 5), "mtp.layers.0.mlp.experts.down_proj": torch.randn(4, 32, 16)}
    ck = tmp_path / "ck"; ck.mkdir()
    keys = sorted(named)
    save_file({k: named[k] for k in keys[::2]}, ck / "model-00001-of-00003.safetensors", metadata={"format": "pt"})
    save_file({k: named[k] for k in keys[1::2]}, ck / "model-00002-of-00003.safetensors", metadata={"format": "pt"})
    save_file(extra, ck / "model-00003-of-00003.safetensors", metadata={"format": "pt"})
    (ck / "config.json").write_text('{"kept": true}')
    return ck, extra


def trained_adapter(tmp_path, path, **kw):
    model, params = M.build(config(path, **kw), torch.device("cpu"))
    opt = torch.optim.AdamW(params, lr=1e-2)
    ids, labels = batch()
    for _ in range(3):
        opt.zero_grad()
        M.loss(model, ids, labels).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        want = model(input_ids=ids).logits
    model.save_pretrained(tmp_path / "adapter")
    return tmp_path / "adapter", want


def grafted_logits(path, out):
    sd = {}
    for f in sorted(out.glob("*.safetensors")):
        sd.update(load_file(f))
    text = {k.replace("model.language_model.", "model."): v for k, v in sd.items()
            if not k.startswith(("model.visual", "mtp."))}
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.load_state_dict(text)
    with torch.no_grad():
        return model.eval()(input_ids=batch()[0]).logits, sd


def test_a_grafted_checkpoint_gives_the_adapted_models_output_and_keeps_what_the_trained_class_never_loads(tmp_path):
    path = tiny(tmp_path)
    ck, extra = original_layout(tmp_path, path)
    adapter, want = trained_adapter(tmp_path, path, rank=4, alpha=6, expert_rank=2, expert_alpha=5)
    report = graft(str(adapter), str(ck), str(tmp_path / "out"))
    got, sd = grafted_logits(path, tmp_path / "out")
    assert torch.allclose(got, want, atol=1e-5)
    assert all(torch.equal(sd[k], v) for k, v in extra.items())
    assert (tmp_path / "out" / "config.json").read_text() == '{"kept": true}'
    assert (tmp_path / "out" / "model-00003-of-00003.safetensors").read_bytes() == (ck / "model-00003-of-00003.safetensors").read_bytes()
    assert report["experts"] == 4 and report["linear"] > 0 and json.load(open(tmp_path / "out" / "graft.json")) == report


def test_graft_refuses_an_adapter_with_a_module_the_checkpoint_lacks(tmp_path):
    path = tiny(tmp_path)
    ck, _ = original_layout(tmp_path, path)
    adapter, _ = trained_adapter(tmp_path, path)
    for f in ck.glob("model-0000[12]*.safetensors"):
        sd = load_file(f)
        sd.pop("model.language_model.layers.1.self_attn.q_proj.weight", None)
        save_file(sd, f, metadata={"format": "pt"})
    with pytest.raises(ValueError, match="q_proj"):
        graft(str(adapter), str(ck), str(tmp_path / "out"))
    assert not (tmp_path / "out").exists()


def test_graft_refuses_to_write_over_an_existing_directory(tmp_path):
    path = tiny(tmp_path)
    ck, _ = original_layout(tmp_path, path)
    adapter, _ = trained_adapter(tmp_path, path)
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        graft(str(adapter), str(ck), str(tmp_path / "out"))

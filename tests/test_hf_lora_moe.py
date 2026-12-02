"""LoRA on a sparse MoE whose routed experts are fused 3D parameters (Qwen3.5/3.6 MoE layout), on a tiny random one."""
import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig

from lmkit.hf_lora import checkpoint
from lmkit.hf_lora import model as M
from lmkit.hf_lora.config import EXPERT_PARAMS, QWEN35_MOE_TARGETS, TrainConfig

VOCAB = 96


def tiny(tmp_path, seed=0):
    """One linear-attention layer and one full-attention layer, 4 routed experts top-2 and a shared expert."""
    torch.manual_seed(seed)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=VOCAB, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4, num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"], linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_conv_kernel_dim=4, max_position_embeddings=128)
    Qwen3_5MoeForCausalLM(cfg).save_pretrained(tmp_path / "m")
    return str(tmp_path / "m")


def config(path, **kw):
    base = dict(model=path, data="d", out_dir="o", dtype="float32", adapter_dtype="float32", rank=4,
                target_modules=QWEN35_MOE_TARGETS, target_parameters=EXPERT_PARAMS, expert_rank=2, grad_ckpt=False)
    return TrainConfig(**{**base, **kw})


def batch():
    torch.manual_seed(1)
    ids = torch.randint(0, VOCAB, (1, 70))
    return ids, ids.clone()


def test_adapters_land_on_both_attention_kinds_the_shared_expert_and_the_routed_experts_only(tmp_path):
    model, _ = M.build(config(tiny(tmp_path)), torch.device("cpu"))
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert all("lora_" in n for n in trained)
    for part in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
                 "self_attn.o_proj", "mlp.shared_expert.down_proj", "mlp.experts.lora_A", "mlp.experts.base_layer.lora_A"):
        assert any(part in n for n in trained), part
    for part in ("in_proj_a", "in_proj_b", "mlp.gate", "shared_expert_gate", "conv1d", "embed_tokens", "lm_head"):
        assert not any(part in n for n in trained), part


def test_expert_adapters_take_their_own_rank(tmp_path):
    model, _ = M.build(config(tiny(tmp_path), rank=4, expert_rank=2), torch.device("cpu"))
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters() if p.requires_grad}
    a = next(s for n, s in shapes.items() if n.endswith("layers.0.mlp.experts.lora_A.default.weight"))
    lin = next(s for n, s in shapes.items() if "self_attn.q_proj.lora_A" in n)
    assert a[0] == 2 * 4 and lin[0] == 4  # peft sizes an expert adapter as rank * n_experts


def test_build_fails_when_an_expert_parameter_gets_no_adapter(tmp_path):
    with pytest.raises(ValueError, match="expert"):
        M.build(config(tiny(tmp_path), target_parameters=("experts.gate_up_proj", "experts.nope")), torch.device("cpu"))


def test_config_refuses_dropout_or_compile_with_expert_adapters():
    for bad in (dict(lora_dropout=0.1), dict(compile=True)):
        with pytest.raises(ValueError):
            config("m", **bad)
    with pytest.raises(ValueError):
        config("m", expert_rank=0)


def test_a_step_moves_the_expert_adapters_and_a_checkpoint_restores_them(tmp_path):
    path = tiny(tmp_path)
    model, params = M.build(config(path), torch.device("cpu"))
    opt = torch.optim.AdamW(params, lr=1e-2)
    ids, labels = batch()
    for _ in range(3):
        opt.zero_grad()
        M.loss(model, ids, labels).backward()
        opt.step()
    moved = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    assert any("mlp.experts" in n and "lora_B" in n and p.abs().sum() > 0 for n, p in moved.items())
    want = M.loss(model, ids, labels).item()
    saved = checkpoint.save(model, opt, 3, tmp_path / "run")

    fresh, fparams = M.build(config(path), torch.device("cpu"))
    assert checkpoint.load(fresh, torch.optim.AdamW(fparams, lr=1e-2), saved) == 3
    assert M.loss(fresh, ids, labels).item() == pytest.approx(want, abs=1e-6)


def test_a_saved_adapter_reloads_with_the_same_expert_targets_and_merges_to_the_same_output(tmp_path):
    path = tiny(tmp_path)
    model, params = M.build(config(path), torch.device("cpu"))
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

    again = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32), tmp_path / "adapter")
    assert sorted(again.peft_config["default"].target_parameters) == sorted(EXPERT_PARAMS)
    merged = again.merge_and_unload().eval()
    assert not any("lora_" in n for n, _ in merged.named_parameters())
    with torch.no_grad():
        assert torch.allclose(merged(input_ids=ids).logits, want, atol=1e-4)


def test_loss_does_not_build_a_generation_cache(tmp_path):
    model, _ = M.build(config(tiny(tmp_path)), torch.device("cpu"))
    seen = {}
    inner = model.get_base_model().model
    hook = inner.register_forward_hook(lambda m, a, kw, out: seen.update(cache=out.past_key_values), with_kwargs=True)
    M.loss(model, *batch())
    hook.remove()
    assert seen["cache"] is None


def test_expert_adapters_alone_train_with_no_linear_targets(tmp_path):
    path = tiny(tmp_path)
    model, _ = M.build(config(path, target_modules=()), torch.device("cpu"))
    trained = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trained and all("mlp.experts" in n for n in trained)
    with pytest.raises(ValueError):
        M.build(config(path, target_modules=(), target_parameters=()), torch.device("cpu"))

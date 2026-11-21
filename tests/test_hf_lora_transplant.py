import pytest
import torch
from peft import LoraConfig, get_peft_model

from hf_lora_fixtures import make_model, make_tokenizer
from lmkit.hf_lora import __main__ as cli
from lmkit.hf_lora.transplant import transplant

tok = make_tokenizer()
V = len(tok)


def make_adapter(path, model, scale_b=0.0):
    pm = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    for n, p in pm.named_parameters():
        if "lora_B" in n:
            p.data.fill_(scale_b)
    pm.save_pretrained(path)
    return pm


def save_target(path, seed):
    m = make_model(V, seed=seed)
    m.save_pretrained(path)
    tok.save_pretrained(path)
    return m


def test_zero_adapter_leaves_the_target_unchanged(tmp_path):
    make_adapter(tmp_path / "ad", make_model(V, seed=1))
    target = save_target(tmp_path / "inst", seed=2)
    out = transplant(str(tmp_path / "ad"), str(tmp_path / "inst"), str(tmp_path / "out"), dtype="float32")
    from transformers import AutoModelForCausalLM
    merged = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    for (n, a), (_, b) in zip(target.state_dict().items(), merged.state_dict().items()):
        assert torch.allclose(a, b), n


def test_nonzero_adapter_adds_scaled_delta_to_the_target_not_the_training_base(tmp_path):
    pm = make_adapter(tmp_path / "ad", make_model(V, seed=1), scale_b=0.05)
    target = save_target(tmp_path / "inst", seed=2)
    out = transplant(str(tmp_path / "ad"), str(tmp_path / "inst"), str(tmp_path / "out"), dtype="float32")
    from transformers import AutoModelForCausalLM
    merged = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32)
    a = pm.get_submodule("base_model.model.model.layers.0.self_attn.q_proj.lora_A.default").weight
    b = pm.get_submodule("base_model.model.model.layers.0.self_attn.q_proj.lora_B.default").weight
    want = target.model.layers[0].self_attn.q_proj.weight + 2.0 * (b @ a)
    assert torch.allclose(merged.model.layers[0].self_attn.q_proj.weight, want, atol=1e-6)
    assert torch.equal(merged.model.layers[0].self_attn.k_proj.weight, target.model.layers[0].self_attn.k_proj.weight)


def test_shape_mismatch_is_refused_before_writing_anything(tmp_path):
    make_adapter(tmp_path / "ad", make_model(V, seed=1))
    from transformers import LlamaConfig, LlamaForCausalLM
    big = LlamaForCausalLM(LlamaConfig(vocab_size=V, hidden_size=48, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2))
    big.save_pretrained(tmp_path / "big")
    tok.save_pretrained(tmp_path / "big")
    with pytest.raises(ValueError, match="expects"):
        transplant(str(tmp_path / "ad"), str(tmp_path / "big"), str(tmp_path / "out"), dtype="float32")
    assert not (tmp_path / "out").exists()


def test_cli_train_reports_descent_failure_as_exit_code_3(tmp_path):
    make_model(V).save_pretrained(tmp_path / "m")
    tok.save_pretrained(tmp_path / "m")
    from lmkit.hf_lora import data
    data.write_token_shards(tmp_path / "s", [tok("the quick brown fox jumps over the lazy dog again")["input_ids"]] * 40,
                            sep_id=tok.eos_token_id, vocab_size=V)
    (tmp_path / "c.toml").write_text(
        f'model="{tmp_path/"m"}"\ndata="{tmp_path/"s"}"\nout_dir="{tmp_path/"o"}"\nseq_len=16\nrank=4\nlr=1e-12\n'
        'max_steps=10\ncheck_steps=10\nsave_every=50\ndtype="float32"\nadapter_dtype="float32"\ngrad_ckpt=false\n'
        'target_modules=["q_proj","v_proj","down_proj"]\n')
    assert cli.main(["train", str(tmp_path / "c.toml")]) == 3
    assert cli.main(["train", str(tmp_path / "c.toml"), "lr=0.005", "out_dir=\"" + str(tmp_path / "o2") + "\""]) == 0

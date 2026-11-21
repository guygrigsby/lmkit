import torch
import torch.nn.functional as F

from hf_lora_fixtures import make_model
from lmkit.hf_lora import model as M
from lmkit.hf_lora.config import TrainConfig


def test_chunked_loss_equals_full_logits_loss_with_ignored_positions():
    m = make_model(64)
    ids = torch.randint(0, 64, (2, 17))
    labels = ids.clone()
    labels[0, :6] = M.IGNORE
    labels[1, 9:] = M.IGNORE
    full = F.cross_entropy(m(input_ids=ids).logits[:, :-1].reshape(-1, 64).float(), labels[:, 1:].reshape(-1),
                           ignore_index=M.IGNORE)
    for chunk in (3, 512):
        assert torch.allclose(M.loss(m, ids, labels, chunk=chunk), full, atol=1e-5)


def test_loss_with_nothing_to_train_is_zero_not_nan():
    m = make_model(64)
    ids = torch.randint(0, 64, (1, 8))
    out = M.loss(m, ids, torch.full_like(ids, M.IGNORE))
    assert out.item() == 0.0


def test_build_wraps_only_targeted_modules_in_the_requested_adapter_dtype(tmp_path):
    make_model(64).save_pretrained(tmp_path / "m")
    cfg = TrainConfig(model=str(tmp_path / "m"), data="d", out_dir="o", dtype="float32", adapter_dtype="float32",
                      rank=4, target_modules=("q_proj", "v_proj"), grad_ckpt=False)
    model, params = M.build(cfg, torch.device("cpu"))
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n and ("q_proj" in n or "v_proj" in n) for n in names)
    assert {p.dtype for p in params} == {torch.float32}


def test_build_fails_loudly_when_targets_match_nothing(tmp_path):
    import pytest
    make_model(64).save_pretrained(tmp_path / "m")
    cfg = TrainConfig(model=str(tmp_path / "m"), data="d", out_dir="o", dtype="float32", adapter_dtype="float32",
                      target_modules=("nope_proj",))
    with pytest.raises(ValueError):
        M.build(cfg, torch.device("cpu"))


def test_softcapping_is_applied_when_the_config_has_it():
    m = make_model(64)
    ids = torch.randint(0, 64, (1, 12))
    plain = M.loss(m, ids, ids).item()
    m.config.final_logit_softcapping = 0.5
    capped = M.loss(m, ids, ids)
    logits = m(input_ids=ids).logits[:, :-1].float()
    ref = F.cross_entropy((0.5 * torch.tanh(logits / 0.5)).reshape(-1, 64), ids[:, 1:].reshape(-1))
    assert torch.allclose(capped, ref, atol=1e-5) and abs(capped.item() - plain) > 1e-4


def test_compiling_layers_does_not_change_parameter_names(tmp_path):
    """torch.compile wrapping a layer renames its parameters (`_orig_mod`), which made adapters saved
    from a compiled run unloadable into a plain model."""
    make_model(64).save_pretrained(tmp_path / "m")
    kw = dict(model=str(tmp_path / "m"), data="d", out_dir="o", dtype="float32", adapter_dtype="float32", rank=4,
              target_modules=("q_proj",), grad_ckpt=False)
    plain, _ = M.build(TrainConfig(**kw), torch.device("cpu"))
    compiled, _ = M.build(TrainConfig(**kw, compile=True), torch.device("cpu"))
    assert list(plain.state_dict()) == list(compiled.state_dict())

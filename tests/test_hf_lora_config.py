import pytest

from lmkit.hf_lora.config import TrainConfig

BASE = dict(model="m", data="d", out_dir="o")


def test_defaults_and_derived_alpha():
    c = TrainConfig(**BASE, rank=32)
    assert c.lora_alpha == 64 and TrainConfig(**BASE, rank=32, alpha=16).lora_alpha == 16


@pytest.mark.parametrize("bad", [dict(seq_len=0), dict(accum=-1), dict(dtype="fp16"), dict(decay_frac=1.5),
                                 dict(warmup_steps=2000), dict(check_steps=5000), dict(lr=0)])
def test_invalid_values_are_rejected_at_construction(bad):
    with pytest.raises(ValueError):
        TrainConfig(**BASE, **bad)


def test_toml_loading_rejects_unknown_keys_and_lists_become_tuples(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('model="m"\ndata="d"\nout_dir="o"\ntarget_modules=["q_proj","v_proj"]\n')
    assert TrainConfig.from_toml(p).target_modules == ("q_proj", "v_proj")
    p.write_text('model="m"\ndata="d"\nout_dir="o"\nlearning_rate=1\n')
    with pytest.raises(ValueError, match="unknown"):
        TrainConfig.from_toml(p)

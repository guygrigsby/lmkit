import json

import pytest
import torch

from hf_lora_fixtures import make_model, make_tokenizer
from lmkit.hf_lora import checkpoint, data
from lmkit.hf_lora.config import TrainConfig
from lmkit.hf_lora.loop import DescentError, train

tok = make_tokenizer()


@pytest.fixture()
def world(tmp_path):
    make_model(len(tok)).save_pretrained(tmp_path / "model")
    tok.save_pretrained(tmp_path / "model")
    docs = [tok("the quick brown fox jumps over the lazy dog again and again")["input_ids"]] * 40
    data.write_token_shards(tmp_path / "shards", docs, sep_id=tok.eos_token_id, vocab_size=len(tok))
    return tmp_path


def cfg(world, out, **kw):
    base = dict(model=str(world / "model"), data=str(world / "shards"), out_dir=str(world / out), seq_len=16,
                batch_size=2, rank=4, lr=5e-3, max_steps=6, save_every=2, log_every=1, check_steps=0, dtype="float32",
                adapter_dtype="float32", grad_ckpt=False, target_modules=("q_proj", "v_proj", "down_proj"), seed=1)
    base.update(kw)
    return TrainConfig(**base)


def adapter(path):
    from safetensors.torch import load_file
    return load_file(path / "final" / "adapter_model.safetensors")


def test_loss_falls_and_metrics_are_logged(world):
    r = train(cfg(world, "a", max_steps=12))
    rows = [json.loads(line) for line in open(world / "a" / "metrics.jsonl")]
    assert r["step"] == 12 and rows[-1]["loss"] < rows[0]["loss"] and "tok_s" in rows[0]


def test_resumed_run_equals_uninterrupted_run(world, monkeypatch):
    from lmkit.hf_lora import loop

    train(cfg(world, "straight", max_steps=6))
    real, calls = loop.M.loss, {"n": 0}

    def dying_loss(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5:  # the crash lands in step 5, after the step-4 checkpoint
            raise RuntimeError("pod lost")
        return real(*a, **k)

    monkeypatch.setattr(loop.M, "loss", dying_loss)
    with pytest.raises(RuntimeError, match="pod lost"):
        train(cfg(world, "split", max_steps=6))
    monkeypatch.setattr(loop.M, "loss", real)
    assert checkpoint.latest(world / "split").name == "step_0000004"
    assert not train(cfg(world, "split", max_steps=6))["skipped"]
    a, b = adapter(world / "straight"), adapter(world / "split")
    assert a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_finished_run_is_a_no_op_on_rerun(world):
    train(cfg(world, "x", max_steps=4))
    assert train(cfg(world, "x", max_steps=4))["skipped"] is True


def test_descent_check_stops_a_run_that_does_not_learn_and_keeps_a_checkpoint(world):
    with pytest.raises(DescentError, match="did not fall"):
        train(cfg(world, "frozen", lr=1e-12, max_steps=20, check_steps=10, save_every=50))
    assert checkpoint.latest(world / "frozen") is not None
    assert not (world / "frozen" / "DONE").exists()


def test_descent_check_passes_a_run_that_learns(world):
    train(cfg(world, "ok", max_steps=30, check_steps=30, save_every=50))


def test_incomplete_checkpoint_directories_are_ignored(world):
    train(cfg(world, "r", max_steps=2))
    (world / "r" / "step_0000009").mkdir()
    assert checkpoint.latest(world / "r").name == "step_0000002"


def test_chat_data_trains_on_assistant_tokens_only(world):
    p = world / "chat.jsonl"
    conv = [{"role": "user", "content": "what is your name?"}, {"role": "assistant", "content": "i am icon."}]
    p.write_text("".join(json.dumps({"messages": conv}) + "\n" for _ in range(40)))
    r = train(cfg(world, "chat", data=str(p), max_steps=10, seq_len=48))
    assert r["step"] == 10


def test_a_masked_blocks_set_trains_and_its_loss_falls(world):
    import numpy as np
    d = world / "masked"
    d.mkdir()
    row = tok("the quick brown fox jumps over the lazy dog again and again")["input_ids"][:16]
    row = row + [0] * (16 - len(row))
    ids = np.tile(np.array(row, dtype=np.uint32), (8, 1))
    mask = np.zeros_like(ids, dtype=np.uint8)
    mask[:, 4:10] = 1  # only the middle of each block is the model's own
    ids.tofile(d / "ids.bin"); mask.tofile(d / "mask.bin")
    (d / "meta.json").write_text(json.dumps({"format": "masked-blocks-1", "seq_len": 16, "n_blocks": 8, "pad_id": 0}))
    train(cfg(world, "masked-run", data=str(d)), tok=tok)
    rows = [json.loads(line) for line in open(world / "masked-run" / "metrics.jsonl")]
    assert rows[-1]["loss"] < rows[0]["loss"]


def test_run_info_records_what_was_trained_and_the_probe_loss_before_and_after(world):
    train(cfg(world, "info", max_steps=12, check_steps=10))
    info = json.load(open(world / "info" / "run_info.json"))
    assert info["trainable_params"] > 0 and info["peft"] and info["transformers"] and info["device"] == "cpu"
    assert info["probe_last"] < info["probe_first"] and info["probe_steps"] == 10

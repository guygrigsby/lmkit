import json

import numpy as np
import pytest

from hf_lora_fixtures import make_tokenizer
from lmkit.hf_lora import data

tok = make_tokenizer()
CONV = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "what is your name?"},
        {"role": "assistant", "content": "i am icon."}, {"role": "user", "content": "who made you?"},
        {"role": "assistant", "content": "aeryx labs"}]


def trained_text(messages):
    ids, mask = data.assistant_mask(messages, tok)
    return [tok.decode([t for t, m in zip(ids, mask) if m])][0], ids, mask


def test_mask_covers_only_assistant_content_and_closing_marker_across_turns():
    text, ids, mask = trained_text(CONV)
    assert text == "i am icon.<end_of_turn>aeryx labs<end_of_turn>"
    assert sum(mask) < len(ids) and mask[0] == 0  # bos, system and user turns untrained


def test_mask_with_no_system_turn_and_trailing_user_turn():
    text, _, _ = trained_text(CONV[1:3] + [{"role": "user", "content": "thanks"}])
    assert text == "i am icon.<end_of_turn>"


def write_chat(path, convs):
    with open(path, "w") as f:
        for c in convs:
            f.write(json.dumps({"messages": c}) + "\n")


def test_chat_blocks_never_split_a_record_pad_and_mask_the_remainder(tmp_path):
    p = tmp_path / "c.jsonl"
    write_chat(p, [CONV[1:3]] * 5)
    cb = data.ChatBlocks(p, tok, seq_len=64, pad_id=tok.pad_token_id)
    one = len(data.assistant_mask(CONV[1:3], tok)[0])
    assert all(len(b[0]) == 64 for b in cb.blocks)
    per_block = 64 // one
    assert len(cb) == -(-5 // per_block)
    ids, lab = cb.block(0)
    assert (lab[per_block * one:] == data.IGNORE).all() and (ids[per_block * one:] == tok.pad_token_id).all()
    assert (lab[lab != data.IGNORE] == ids[lab != data.IGNORE]).all()


def test_overlong_and_assistantless_records_are_dropped_and_counted(tmp_path):
    p = tmp_path / "c.jsonl"
    long_conv = [{"role": "user", "content": "x " * 200}, {"role": "assistant", "content": "y"}]
    write_chat(p, [CONV[1:3], long_conv, [{"role": "user", "content": "hi"}]])
    cb = data.ChatBlocks(p, tok, seq_len=64, pad_id=0)
    assert cb.dropped == 2 and len(cb) == 1


def test_token_shards_round_trip_uint32_above_16_bits(tmp_path):
    big = 262_000
    n = data.write_token_shards(tmp_path, [[big, 1, 2, 3], [4, 5, 6]], sep_id=7, vocab_size=262_144)
    ts = data.TokenShards(tmp_path, seq_len=4)
    assert n == 9 and len(ts) == 2
    ids, lab = ts.block(0)
    assert ids.tolist() == [big, 1, 2, 3] and lab.tolist() == ids.tolist()


def test_token_shards_reject_a_truncated_file(tmp_path):
    data.write_token_shards(tmp_path, [[1, 2, 3, 4]], sep_id=0, vocab_size=10)
    with open(tmp_path / "tokens.bin", "ab") as f:
        f.write(b"\0\0\0\0")
    with pytest.raises(ValueError, match="meta.json"):
        data.TokenShards(tmp_path, seq_len=2)


class Counting:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def block(self, i):
        return np.full(2, i), np.full(2, i)


def test_batches_are_pure_functions_of_the_step_and_ranks_partition_each_epoch():
    a, b = data.Batches(Counting(12), seed=3, world=2, rank=0, batch_size=2), data.Batches(Counting(12), seed=3, world=2, rank=1, batch_size=2)
    assert (a.get(5)[0] == data.Batches(Counting(12), seed=3, world=2, rank=0, batch_size=2).get(5)[0]).all()
    seen = [int(x) for n in range(3) for r in (a, b) for x in r.get(n)[0][:, 0]]
    assert sorted(seen) == list(range(12))  # three steps x two ranks x two blocks = one epoch, no repeats
    again = [int(a.get(n)[0][0, 0]) for n in range(3, 6)]
    assert again != [int(a.get(n)[0][0, 0]) for n in range(3)]  # next epoch is reshuffled

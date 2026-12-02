"""Training blocks for LoRA: text shards (continued pretraining), chat records (SFT) and blocks masked ahead of
time (agent trajectories).

All sources hold fixed-length blocks of `(input_ids, labels)` with -100 on untrained positions;
`Batches` hands them out in a seeded order that is a pure function of the micro-step index, so a
resumed run sees exactly the blocks an uninterrupted one would.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

IGNORE = -100


class TokenShards:
    """`tokens.bin` (uint32) plus `meta.json` {"vocab_size", "sep_id", "n_tokens"}, cut into blocks."""

    def __init__(self, directory: str | Path, seq_len: int):
        d = Path(directory)
        self.meta = json.load(open(d / "meta.json"))
        self.tokens = np.memmap(d / "tokens.bin", dtype=np.uint32, mode="r")
        if len(self.tokens) != self.meta["n_tokens"]:
            raise ValueError(f"tokens.bin has {len(self.tokens)} tokens, meta.json says {self.meta['n_tokens']}")
        self.seq_len = seq_len
        self.n = len(self.tokens) // seq_len
        if self.n == 0:
            raise ValueError("fewer tokens than one block")

    def __len__(self) -> int:
        return self.n

    def block(self, i: int):
        ids = self.tokens[i * self.seq_len:(i + 1) * self.seq_len].astype(np.int64)
        return ids, ids.copy()


def write_token_shards(directory: str | Path, docs, sep_id: int, vocab_size: int) -> int:
    """Concatenate token-id lists, each followed by `sep_id`, into tokens.bin; returns the count."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(d / "tokens.bin", "wb") as f:
        for doc in docs:
            arr = np.asarray(list(doc) + [sep_id], dtype=np.uint32)
            f.write(arr.tobytes())
            n += len(arr)
    json.dump({"vocab_size": vocab_size, "sep_id": sep_id, "n_tokens": n}, open(d / "meta.json", "w"))
    return n


class MaskedBlocks:
    """Blocks rendered and masked ahead of time: `ids.bin` (uint32) and `mask.bin` (uint8, 1 where the token is
    trained), both `n_blocks * seq_len`, with `meta.json` {"format", "seq_len", "n_blocks", "pad_id"}. For data
    whose loss mask the trainer cannot derive from a chat record, such as an agent trajectory where the model's
    own tokens and tool output alternate inside one turn."""
    FORMAT = "masked-blocks-1"

    def __init__(self, directory: str | Path, seq_len: int):
        d = Path(directory)
        self.meta = json.load(open(d / "meta.json"))
        if self.meta.get("format") != self.FORMAT:
            raise ValueError(f"{d}: format {self.meta.get('format')!r}, this reader knows {self.FORMAT!r}")
        if self.meta["seq_len"] != seq_len:
            raise ValueError(f"{d} was built for seq_len {self.meta['seq_len']}, the run asks for {seq_len}")
        self.n = self.meta["n_blocks"]
        self.ids = np.memmap(d / "ids.bin", dtype=np.uint32, mode="r", shape=(self.n, seq_len))
        self.mask = np.memmap(d / "mask.bin", dtype=np.uint8, mode="r", shape=(self.n, seq_len))

    def __len__(self) -> int:
        return self.n

    def block(self, i: int):
        ids = self.ids[i].astype(np.int64)
        return ids, np.where(self.mask[i] == 1, ids, IGNORE)


def assistant_mask(messages: list[dict], tok) -> tuple[list[int], list[int]]:
    """Token ids of one conversation and a 0/1 mask that is 1 on the final assistant turn's content
    and its closing turn marker. The sequence is the *generation prompt* for everything before that
    turn, followed by the answer, so the model trains on exactly what it sees when served. This
    matters for Gemma 4, whose generation prompt ends with an empty thinking channel that a rendered
    history leaves out. The closing marker is whatever the template writes after the content. Earlier
    assistant turns are context, not trained."""
    if messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant turn to train on")

    def enc(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    content = messages[-1]["content"]
    full = tok.apply_chat_template(messages, tokenize=False)
    at = full.rfind(content)
    if at < 0:
        raise ValueError("the chat template does not render the assistant content verbatim")
    prompt = enc(tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True))
    answer = enc(content + full[at + len(content):])
    mask = [0] * len(prompt) + [1] * len(answer)
    end = len(mask)
    while end > len(prompt) and tok.decode((prompt + answer)[end - 1:end]).strip() == "":
        mask[end - 1] = 0  # the newline after the closing marker is not trained
        end -= 1
    return prompt + answer, mask


class ChatBlocks:
    """Chat records packed greedily into blocks that never split a record. Records longer than the
    block are dropped (counted in `.dropped`); the remainder of each block is padding, masked out."""

    def __init__(self, path: str | Path, tok, seq_len: int, pad_id: int):
        self.seq_len, self.pad_id, self.dropped = seq_len, pad_id, 0
        self.blocks: list[tuple[list[int], list[int]]] = []
        cur_ids: list[int] = []
        cur_lab: list[int] = []
        for line in open(path):
            if not line.strip():
                continue
            messages = json.loads(line)["messages"]
            if messages[-1]["role"] != "assistant":
                self.dropped += 1
                continue
            ids, mask = assistant_mask(messages, tok)
            if len(ids) > seq_len or not any(mask):
                self.dropped += 1
                continue
            if len(cur_ids) + len(ids) > seq_len:
                self._flush(cur_ids, cur_lab)
                cur_ids, cur_lab = [], []
            cur_ids += ids
            cur_lab += [t if m else IGNORE for t, m in zip(ids, mask)]
        if cur_ids:
            self._flush(cur_ids, cur_lab)
        if not self.blocks:
            raise ValueError("no usable chat records")

    def _flush(self, ids, lab):
        pad = self.seq_len - len(ids)
        self.blocks.append((ids + [self.pad_id] * pad, lab + [IGNORE] * pad))

    def __len__(self) -> int:
        return len(self.blocks)

    def block(self, i: int):
        ids, lab = self.blocks[i]
        return np.asarray(ids, dtype=np.int64), np.asarray(lab, dtype=np.int64)


class Batches:
    """`get(n)` is the micro-batch for micro step n on this rank: a pure function of
    (source, seed, world, rank, batch_size, n). Ranks take interleaved slices of one shuffled order,
    reshuffled every epoch."""

    def __init__(self, source, seed: int, world: int = 1, rank: int = 0, batch_size: int = 1):
        self.source, self.seed, self.world, self.rank, self.bs = source, seed, world, rank, batch_size
        self._perm: dict[int, np.ndarray] = {}

    def _order(self, epoch: int) -> np.ndarray:
        if epoch not in self._perm:
            self._perm = {epoch: np.random.default_rng([self.seed, epoch]).permutation(len(self.source))}
        return self._perm[epoch]

    def index(self, n: int, b: int) -> int:
        g = (n * self.world + self.rank) * self.bs + b
        return int(self._order(g // len(self.source))[g % len(self.source)])

    def get(self, n: int):
        rows = [self.source.block(self.index(n, b)) for b in range(self.bs)]
        return (torch.from_numpy(np.stack([r[0] for r in rows])), torch.from_numpy(np.stack([r[1] for r in rows])))

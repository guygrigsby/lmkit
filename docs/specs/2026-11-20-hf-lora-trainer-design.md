# HF LoRA trainer

A trainer for LoRA on Hugging Face causal LMs, first target Gemma 4 12B. It replaces
`examples/gemma_cpt/probe.py`, which measures speed on random tokens and learns nothing. One
trainer serves two jobs in the ML insurance loop (training repo, ADR 0002): continued
pretraining of the base on text shards, and the identity SFT on the transplanted model.
Existing `pretrain.py` and `sft.py` train from-scratch ChatML models and stay as they are.

## Scope

In: LoRA training on one or many GPUs through `lmkit.distributed`, two data sources, resume,
adapter-only checkpoints, the transplant (apply a trained adapter to a different checkpoint),
a loss-descent check. Out: full fine-tuning, QLoRA, FSDP, evals (they live in `lmkit.eval`),
choosing hyperparameters.

## Pieces

| piece | role |
|---|---|
| `lmkit/hf_lora/config.py` | `TrainConfig`, a frozen value object: model path, data, seq length, batch per rank, accumulation, rank, alpha, lr, schedule, steps, seed, attention route, checkpoint cadence. Validates at construction. |
| `lmkit/hf_lora/data.py` | the two data sources behind one `Batches` iterator, see below |
| `lmkit/hf_lora/attention.py` | the "fast" attention route from the probe: head_dim up to 256 on torch flash or flash-attn windowed, head_dim 512 on sdpa. Registered once; selectable by name |
| `lmkit/hf_lora/model.py` | load model, wrap in peft with bf16 adapters, per-layer `torch.compile`, gradient checkpointing, chunked checkpointed loss that never materializes full-vocab logits |
| `lmkit/hf_lora/loop.py` | step loop: accumulate, sync grads, clip, step, log, checkpoint, descent check |
| `lmkit/hf_lora/checkpoint.py` | adapter-only checkpoints with optimizer, step, RNG and data position; atomic write; resume |
| `lmkit/hf_lora/transplant.py` | load a target checkpoint, apply an adapter, write merged weights |
| `lmkit/hf_lora/__main__.py` | `python -m lmkit.hf_lora train|transplant` reading a TOML config, so a cloud job is one shell command |

## Data

Both sources yield `(input_ids, labels)` blocks of the configured length, with `-100` on
positions that are not trained.

- Text shards (CPT): flat token files of `uint32` with a `meta.json` (vocab size, document
  separator id, token count). `uint32` because Gemma's vocabulary is 262,144; the existing
  `uint16` shards cannot hold it. Documents are concatenated with the separator and cut into
  blocks. Labels are the inputs shifted by one, nothing masked.
- Chat records (SFT): JSONL of `{"messages": [...]}` ending in an assistant turn, rendered with the
  model tokenizer's own chat template. Each sequence is the generation prompt for everything
  before the final assistant turn, then the answer and the template's closing marker; only the
  answer and marker are trained, earlier turns including earlier assistant turns are context. This
  is the form the model sees when served, which matters for Gemma 4: its generation prompt ends
  with an empty thinking channel (`<|channel>thought\n<channel|>`) that a rendered history omits,
  and a first version that trained on rendered histories failed on the real template for that
  reason. Serving must therefore stay in non-thinking mode. Records are packed into blocks
  without crossing a record boundary and the remainder is padded and masked.

Order is a seeded permutation of blocks. The position in that permutation is part of the
checkpoint, so a resumed run sees exactly the blocks the interrupted run would have. Ranks
take interleaved slices of the same permutation.

## Loss-descent check

bf16 adapters can fail to learn without any error. The loss on one fixed batch (the first block
of the run's order) is measured before training and again at step `check_steps`; the run stops
with exit code 3 unless it fell by at least `min_drop` (relative, default 0.1 percent). A fixed
batch means data noise cannot hide or fake learning, which a comparison of running means did not
manage: it passed a run with a learning rate of 1e-12. The check is on by default, skipped on
resume, and the stop leaves a checkpoint so the log can be read.

## Checkpoints and resume

Written every `save_every` steps and at the end: adapter weights (safetensors), optimizer
state, step, RNG states and the data position, to a temp directory then renamed so an
interrupted write never leaves a half checkpoint. `train` with an existing run directory
resumes from the newest complete checkpoint and is a no-op if the run finished. The adapter's
random initialisation is seeded from `seed`, so an uninterrupted run and a resumed one start
from the same adapter. The learning-rate schedule depends on `max_steps` (the last step runs at
`min_lr`), so a resume must keep `max_steps` unchanged. A resumed run
must produce the same adapter as an uninterrupted one at equal steps; a test checks it.

## Transplant

`transplant --adapter A --target T --out O` loads `T` (the instruct checkpoint), applies
adapter `A` (trained on the base) and writes merged weights. Both checkpoints must share
architecture and tensor shapes, checked before any weight is touched. The result is
`instruct + delta`, the ADR 0001 transplant.

## Outputs

`metrics.jsonl` (step, loss, tokens per second, peak memory, learning rate), the checkpoints,
and the final adapter. Under `lmkit.cloudjob` the run directory is `$LMKIT_OUT_DIR`.

## Tests

On CPU with a tiny random Llama config, no downloads: masks cover assistant tokens only and
survive a template with a system turn; blocks never cross records; resume equals
uninterrupted; the descent check stops a run with a zero learning rate; transplant refuses a
shape mismatch and, for a zero adapter, returns the target unchanged; the chunked loss equals
the full-logits loss. A GPU smoke run on Gemma 4 12B is a separate manual job, not CI.

## Open

- Training on thinking-mode traces: not supported, the identity data is non-thinking.
- Whether the SFT stage trains the same LoRA targets (attention and MLP projections) as CPT, or
  a smaller set. Default: the same, at a lower rank.

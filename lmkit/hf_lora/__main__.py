"""python -m lmkit.hf_lora train CONFIG.toml [key=value ...]
python -m lmkit.hf_lora transplant --adapter DIR --target MODEL --out DIR
python -m lmkit.hf_lora graft --adapter DIR --checkpoint DIR --out DIR

Exit codes: 0 done, 3 the loss-descent check stopped the run."""
from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lmkit.hf_lora")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("config")
    t.add_argument("overrides", nargs="*", help="key=value, value parsed as TOML")
    x = sub.add_parser("transplant")
    x.add_argument("--adapter", required=True)
    x.add_argument("--target", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--dtype", default="bfloat16")
    g = sub.add_parser("graft", help="write the adapter into a copy of the original checkpoint files")
    g.add_argument("--adapter", required=True)
    g.add_argument("--checkpoint", required=True)
    g.add_argument("--out", required=True)
    a = p.parse_args(argv)

    if a.cmd == "train":
        import tomllib

        from lmkit.hf_lora.config import TrainConfig
        from lmkit.hf_lora.loop import DescentError, train

        over = {k: tomllib.loads(f"v = {v}")["v"] if v[:1] in '"[0123456789tf-' else v
                for k, v in (o.split("=", 1) for o in a.overrides)}
        try:
            train(TrainConfig.from_toml(a.config, **over))
        except DescentError as e:
            print(f"hf_lora: stopped: {e}", file=sys.stderr)
            return 3
        return 0
    if a.cmd == "graft":
        from lmkit.hf_lora.graft import graft

        print(graft(a.adapter, a.checkpoint, a.out))
        return 0
    from lmkit.hf_lora.transplant import transplant

    print(transplant(a.adapter, a.target, a.out, a.dtype))
    return 0


if __name__ == "__main__":
    sys.exit(main())

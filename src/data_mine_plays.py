"""H1a: mine (speech -> reply) dialogue pairs from the plays as chat SFT examples.

usage: python src/data_mine_plays.py --n 3000 --out data/sft/plays.jsonl
"""
import argparse
import random

from common import DATA, SYSTEM_PROMPT, write_jsonl
from plays import scenes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default=str(DATA / "sft" / "plays.jsonl"))
    args = ap.parse_args()
    pairs = []
    for sc in scenes():
        for (a_sp, a), (b_sp, b) in zip(sc, sc[1:]):
            if a_sp != b_sp and 30 <= len(a) <= 400 and 60 <= len(b) <= 600:
                pairs.append((a, b))
    random.Random(0).shuffle(pairs)
    rows = [{"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": a}, {"role": "assistant", "content": b}]}
            for a, b in pairs[:args.n]]
    write_jsonl(args.out, rows)
    print(f"candidate pairs={len(pairs)} written={len(rows)}")


if __name__ == "__main__":
    main()

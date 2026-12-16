"""Paired bootstrap CI for the composite difference between two scored runs (same 100 prompts).

usage: python src/bootstrap.py A.scores.jsonl B.scores.jsonl [metric]
"""
import sys

import numpy as np

from common import read_jsonl


def main():
    a, b = read_jsonl(sys.argv[1]), read_jsonl(sys.argv[2])
    k = sys.argv[3] if len(sys.argv) > 3 else "composite"
    da = {r["id"]: r[k] for r in a}
    d = np.array([r[k] - da[r["id"]] for r in b])
    rng = np.random.default_rng(0)
    boots = rng.choice(d, (10000, len(d))).mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"{k}: B-A = {d.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  P(B>A)={np.mean(boots > 0):.3f}")


if __name__ == "__main__":
    main()

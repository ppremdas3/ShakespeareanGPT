"""Secondary metric: reference-based factual correctness on the 67 Dolly eval prompts.

The judge compares the reply's factual content with Dolly's human-written reference answer (style ignored)
and returns CORRECTNESS 1-5. Added after H2.1 showed the relevance judge ignores hallucinations.

usage: python src/score_correctness.py GENS.jsonl [GENS2.jsonl ...]
Writes GENS.correctness.json (mean, per-item) and prints a table.
"""
import json
import re
import sys

from datasets import load_dataset

from common import JUDGE, read_jsonl
from llm import generate_batch, load_chat

PROMPT = """Compare a chatbot's answer with a trusted reference answer. The chatbot deliberately speaks in old-fashioned Shakespearean English; IGNORE style entirely and judge only factual content.

CORRECTNESS (1-5):
 1 = main claim contradicts the reference or is fabricated; 2 = mostly wrong, or contains a serious false claim; 3 = partly correct but with notable errors or omissions; 4 = correct with minor inaccuracies; 5 = fully consistent with the reference (extra true detail is fine).
For open-ended or opinion questions, judge whether the answer's factual claims are plausible and consistent with the reference.

Question: {q}

Reference answer:
{ref}

Chatbot answer:
<<<
{a}
>>>

Respond with ONLY a JSON object like {{"correctness": 3}}."""


def main():
    files = sys.argv[1:]
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    ref = {r["instruction"]: r["response"] for r in dolly}
    model, tok = load_chat(JUDGE)
    for path in files:
        rows = [r for r in read_jsonl(path) if r["id"].startswith("dolly")]
        convs = [[{"role": "user", "content": PROMPT.format(q=r["messages"][-1]["content"],
                                                             ref=ref[r["messages"][-1]["content"]][:1500],
                                                             a=r["response"][:2000])}] for r in rows]
        outs, _ = generate_batch(model, tok, convs, max_tokens=16, temp=0.0, batch_size=16)
        scores = []
        for o in outs:
            m = re.search(r'"?correctness"?\s*:\s*([1-5])', o)
            scores.append(int(m.group(1)) if m else 1)
        mean = sum(scores) / len(scores)
        json.dump({"correctness_mean": round(mean, 3), "n": len(scores),
                   "items": [{"id": r["id"], "correctness": s} for r, s in zip(rows, scores)]},
                  open(path.replace(".jsonl", ".correctness.json"), "w"), indent=1)
        print(f"{mean:.3f}  {path}")


if __name__ == "__main__":
    main()

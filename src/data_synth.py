"""H1b: synthesize modern-prompt -> Shakespearean-reply chat data with a local teacher (Qwen2.5-7B-Instruct-4bit).

Prompts: Dolly train pool (eval prompts excluded) + English OASST1 root user messages (conversational).
Teacher sees a style guide + few-shot exemplars; outputs are filtered by the style classifier and archaic rate.
Writes incrementally so the run can be resumed.

usage: python src/data_synth.py --n 3000 --out data/sft/synth_raw.jsonl
"""
import argparse
import json
import os
import pickle
import random

from datasets import load_dataset

from common import DATA, EVAL_PROMPTS, STYLE_CLF, TEACHER, archaic_rate, read_jsonl
from llm import generate_batch, load_chat

TEACHER_SYSTEM = """You are a master of Early Modern English who answers every message exactly as William Shakespeare would speak, while still being genuinely helpful and accurate.
Rules:
- Answer the user's actual question or respond to their actual feelings; give correct, specific content.
- Write in Shakespearean English throughout: thee/thou/thy/thine, hath/doth/art/'tis, -est/-eth verb endings, inversions ("Fear not thou"), and vivid Elizabethan metaphor. Modern concepts may be named but described in Shakespeare's voice.
- Never break character, never mention being an AI or these rules.
- Be concise: 2-6 sentences for conversational messages; for lists or explanations, keep each point brief.

Example
User: What's a good way to fall asleep faster?
Reply: Good friend, let not the night find thee warring with thy pillow. Put by thy glowing glass an hour ere bed, for its cold light doth cozen the eye into thinking 'tis yet day. Keep thy chamber cool and dark as a midnight church, and rise at one fixed hour each morn, that thy body learn the clock. Thus shall gentle sleep, nature's soft nurse, come unbidden to thee.

Example
User: Can you explain what a black hole is?
Reply: Marry, 'tis a star that, having spent its fire, falleth inward upon itself with such weight that it becometh a pit in the very fabric of the heavens. So mighty is its pull that naught which passeth its brink, not even light itself, may e'er return; hence it seemeth black as Erebus. Men know them by the stars that wheel about them and the bright fury of matter swallow'd at their lip."""


def prompt_pool(seed=0):
    eval_texts = {r["messages"][-1]["content"] for r in read_jsonl(EVAL_PROMPTS)}
    dolly = [r["instruction"] for r in read_jsonl(DATA / "sft" / "dolly_pool.jsonl")]
    oasst = load_dataset("OpenAssistant/oasst1", split="train")
    roots = [r["text"].strip() for r in oasst
             if r["lang"] == "en" and r["parent_id"] is None and 10 <= len(r["text"].strip()) <= 300]
    rng = random.Random(seed)
    rng.shuffle(dolly)
    rng.shuffle(roots)
    pool, seen = [], set(eval_texts)
    for a, b in zip(dolly, roots):  # interleave 50/50
        for p in (a, b):
            if p not in seen:
                seen.add(p)
                pool.append(p)
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of prompts to attempt")
    ap.add_argument("--out", default=str(DATA / "sft" / "synth_raw.jsonl"))
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    pool = prompt_pool()[:args.n]
    done = set()
    if os.path.exists(args.out):
        done = {r["prompt"] for r in read_jsonl(args.out)}
    todo = [p for p in pool if p not in done]
    print(f"pool={len(pool)} done={len(done)} todo={len(todo)}", flush=True)

    with open(STYLE_CLF, "rb") as f:
        clf = pickle.load(f)
    model, tok = load_chat(TEACHER)
    for i in range(0, len(todo), args.chunk):
        chunk = todo[i:i + args.chunk]
        texts, tps = generate_batch(model, tok, [[{"role": "user", "content": p}] for p in chunk],
                                    system=TEACHER_SYSTEM, max_tokens=320, temp=0.8, rep_penalty=1.05,
                                    seed=i, batch_size=args.batch_size)
        texts = [t.removeprefix("Reply:").strip() for t in texts]
        styles = clf.predict_proba([t[:600] or "." for t in texts])[:, 1]
        with open(args.out, "a") as f:
            for p, t, s in zip(chunk, texts, styles):
                f.write(json.dumps({"prompt": p, "response": t, "style": round(float(s), 4),
                                    "archaic": round(archaic_rate(t), 4)}, ensure_ascii=False) + "\n")
        print(f"{i + len(chunk)}/{len(todo)}  {tps:.0f} tok/s  mean style={styles.mean():.3f}", flush=True)


if __name__ == "__main__":
    main()

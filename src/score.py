"""Score a generations file on the locked eval protocol.

style      = P(Shakespeare) from the char n-gram classifier (data/eval/style_clf.pkl)
relevance  = 1-5 from local LLM judge (Qwen2.5-7B-Instruct-4bit), style-agnostic rubric
fluency    = 1-5 from the same judge (coherence, grammar, no repetition/truncation; archaic English is fine)
composite  = style * (relevance-1)/4 * (fluency-1)/4   (per item, then mean)  <- PRIMARY METRIC
Also: archaic-marker rate, sentence-embedding prompt/reply similarity, distinct-2, mean length.

usage: python src/score.py GENERATIONS.jsonl [--run-id run_001 --hypothesis H0b --change "..."]
Writes GENERATIONS.scores.jsonl, GENERATIONS.summary.json and appends to data/trajectory.jsonl.
"""
import argparse
import json
import pickle
import re
from datetime import datetime

import numpy as np

from common import DATA, JUDGE, STYLE_CLF, archaic_rate, read_jsonl, write_jsonl
from llm import generate_batch, load_chat

JUDGE_PROMPT = """You are grading a chatbot reply. The chatbot is SUPPOSED to speak in old-fashioned Shakespearean English; do NOT penalise archaic words or poetic style. Judge only:

RELEVANCE (1-5): Does the reply actually address the user's last message, helpfully and with correct content?
 1 = ignores the message / nonsense; 2 = barely related; 3 = partly addresses it or vague; 4 = addresses it well with minor gaps; 5 = fully, specifically and correctly addresses it.
FLUENCY (1-5): Is the reply coherent and well-formed text?
 1 = gibberish or broken; 2 = largely incoherent or heavily repetitive; 3 = understandable but awkward or cut off; 4 = coherent with small flaws; 5 = polished and coherent.

Conversation:
{conv}

Chatbot reply:
<<<
{reply}
>>>

Respond with ONLY a JSON object like {{"relevance": 3, "fluency": 4}}."""


def fmt_conv(messages):
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)


def parse_scores(text):
    rel = re.search(r'"?relevance"?\s*:\s*([1-5])', text)
    flu = re.search(r'"?fluency"?\s*:\s*([1-5])', text)
    return (int(rel.group(1)) if rel else 1, int(flu.group(1)) if flu else 1, bool(rel and flu))


def distinct2(texts):
    bigrams = [tuple(t.split()[i:i + 2]) for t in texts for i in range(len(t.split()) - 1)]
    return len(set(bigrams)) / max(len(bigrams), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gens")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--hypothesis", default=None)
    ap.add_argument("--change", default="")
    args = ap.parse_args()

    rows = read_jsonl(args.gens)
    replies = [r["response"] for r in rows]

    with open(STYLE_CLF, "rb") as f:
        clf = pickle.load(f)
    style = clf.predict_proba([t[:600] if t.strip() else "." for t in replies])[:, 1]

    model, tok = load_chat(JUDGE)
    judge_convs = [[{"role": "user", "content": JUDGE_PROMPT.format(conv=fmt_conv(r["messages"]), reply=r["response"][:2000])}]
                   for r in rows]
    outs, _ = generate_batch(model, tok, judge_convs, max_tokens=24, temp=0.0, batch_size=16)
    parsed = [parse_scores(o) for o in outs]
    del model

    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    q = st.encode([r["messages"][-1]["content"] for r in rows], normalize_embeddings=True)
    a = st.encode([t if t.strip() else "." for t in replies], normalize_embeddings=True)
    sim = (q * a).sum(1)

    scored = []
    for r, s, (rel, flu, ok), sm in zip(rows, style, parsed, sim):
        comp = float(s) * (rel - 1) / 4 * (flu - 1) / 4
        scored.append({"id": r["id"], "category": r["category"], "style": round(float(s), 4), "relevance": rel,
                       "fluency": flu, "judge_parsed": ok, "archaic": round(archaic_rate(r["response"]), 4),
                       "sim": round(float(sm), 4), "composite": round(comp, 4),
                       "prompt": r["messages"][-1]["content"], "response": r["response"]})
    write_jsonl(args.gens.replace(".jsonl", ".scores.jsonl"), scored)

    def m(k, sub=None):
        xs = [x[k] for x in scored if sub is None or sub(x)]
        return round(float(np.mean(xs)), 4)

    summary = {
        "composite": m("composite"), "style": m("style"), "relevance": m("relevance"), "fluency": m("fluency"),
        "archaic": m("archaic"), "sim": m("sim"), "distinct2": round(distinct2(replies), 4),
        "mean_words": round(float(np.mean([len(t.split()) for t in replies])), 1),
        "composite_dolly": m("composite", lambda x: x["id"].startswith("dolly")),
        "composite_chat": m("composite", lambda x: not x["id"].startswith("dolly")),
        "judge_parse_rate": m("judge_parsed"), "n": len(scored),
    }
    with open(args.gens.replace(".jsonl", ".summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if args.run_id:
        with open(DATA / "trajectory.jsonl", "a") as f:
            f.write(json.dumps({"run_id": args.run_id, "hypothesis": args.hypothesis, "change_summary": args.change,
                                "gens": args.gens, **summary, "timestamp": datetime.now().isoformat(timespec="seconds")}) + "\n")


if __name__ == "__main__":
    main()

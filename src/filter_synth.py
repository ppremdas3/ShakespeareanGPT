"""Filter teacher outputs (data/sft/synth_raw.jsonl) into chat SFT rows (data/sft/synth.jsonl).

Keep if (style >= 0.4 OR archaic >= 0.03), non-empty, ends with sentence punctuation, and no AI/meta leakage.
"""
import re

from common import DATA, SYSTEM_PROMPT, read_jsonl, write_jsonl

LEAK = re.compile(r"\b(as an ai|language model|as told by shakespeare|in shakespearean (english|style))\b", re.I)


def keep(r):
    t = r["response"].strip()
    return (t and (r["style"] >= 0.4 or r["archaic"] >= 0.03)
            and t[-1] in ".!?\"')*" and not LEAK.search(t))


def main():
    raw = read_jsonl(DATA / "sft" / "synth_raw.jsonl")
    kept = [r for r in raw if keep(r)]
    write_jsonl(DATA / "sft" / "synth.jsonl", [
        {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": r["prompt"]},
                      {"role": "assistant", "content": r["response"].strip()}]} for r in kept])
    print(f"raw={len(raw)} kept={len(kept)} ({len(kept) / max(len(raw), 1):.0%})")


if __name__ == "__main__":
    main()

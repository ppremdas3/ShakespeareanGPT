"""Generate replies to the fixed eval prompts with an MLX chat model (optionally + LoRA adapter).

usage: python src/generate.py --model mlx-community/Qwen2.5-1.5B-Instruct-bf16 [--adapter DIR] --out FILE [--no-system]
"""
import argparse
import json

from common import EVAL_PROMPTS, SYSTEM_PROMPT, read_jsonl, write_jsonl
from llm import generate_batch, load_chat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-system", action="store_true")
    ap.add_argument("--system", default=None, help="override system prompt text")
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    system = None if args.no_system else (args.system or SYSTEM_PROMPT)
    rows = read_jsonl(EVAL_PROMPTS)
    model, tok = load_chat(args.model, args.adapter)
    texts, tps = generate_batch(model, tok, [r["messages"] for r in rows], system=system,
                                max_tokens=args.max_tokens, temp=args.temp)
    out = [{**r, "response": t} for r, t in zip(rows, texts)]
    write_jsonl(args.out, out)
    meta = {"model": args.model, "adapter": args.adapter, "system": system, "temp": args.temp,
            "gen_tokens_per_sec_batched": round(tps, 1)}
    with open(args.out.replace(".jsonl", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

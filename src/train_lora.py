"""Build an SFT mix and LoRA-fine-tune a chat model with mlx_lm.

usage:
  python src/train_lora.py --name h2_q15_synth --model mlx-community/Qwen2.5-1.5B-Instruct-bf16 \
      --mix data/sft/synth.jsonl:1.0 [data/sft/plays.jsonl:0.3] --iters 600 --rank 16 --lr 1e-4
Mix weights are fractions of each file's rows to include. Output: checkpoints/<name>/ (adapters + config + data).
"""
import argparse
import json
import random
import subprocess
import sys

import yaml

from common import ROOT, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mix", nargs="+", required=True, help="path:fraction")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-layers", type=int, default=-1)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--no-mask-prompt", action="store_true", help="train on prompt tokens too (for raw text CPT)")
    ap.add_argument("--resume-adapter", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = ROOT / "checkpoints" / args.name
    rng = random.Random(args.seed)
    rows = []
    for spec in args.mix:
        path, frac = spec.rsplit(":", 1)
        r = read_jsonl(ROOT / path)
        rng.shuffle(r)
        rows += r[:int(len(r) * float(frac))]
    rng.shuffle(rows)
    n_val = max(50, len(rows) // 20)
    write_jsonl(out / "data" / "valid.jsonl", rows[:n_val])
    write_jsonl(out / "data" / "train.jsonl", rows[n_val:])

    cfg = {
        "model": args.model, "train": True, "data": str(out / "data"), "fine_tune_type": "lora",
        "optimizer": "adamw", "mask_prompt": not args.no_mask_prompt, "num_layers": args.num_layers,
        "batch_size": args.batch_size, "iters": args.iters, "val_batches": -1, "learning_rate": args.lr,
        "steps_per_report": 25, "steps_per_eval": max(100, args.iters // 4), "save_every": args.iters,
        "adapter_path": str(out / "adapters"), "max_seq_length": args.max_seq_length, "grad_checkpoint": True,
        "seed": args.seed, "lora_parameters": {"rank": args.rank, "scale": args.scale, "dropout": args.dropout},
        "lr_schedule": {"name": "cosine_decay", "warmup": max(20, args.iters // 20), "arguments": [args.lr, args.iters, args.lr * 0.1]},
    }
    if args.resume_adapter:
        cfg["resume_adapter_file"] = args.resume_adapter
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(json.dumps({"name": args.name, "train_rows": len(rows) - n_val, "valid_rows": n_val}))
    sys.exit(subprocess.call([sys.executable, "-m", "mlx_lm", "lora", "-c", str(out / "config.yaml")]))


if __name__ == "__main__":
    main()

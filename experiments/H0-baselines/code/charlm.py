"""H0a: the legacy char-level Shakespeare GPT, with its engineering fixed.

Fixes vs legacy/custom-training.py: pre-norm blocks, fused multi-head attention (SDPA), AdamW with warmup + cosine
decay, MPS device, 5000 iterations (legacy: 100), in-memory data (legacy re-read the file every batch), periodic
eval, torch.save state_dict instead of pickling the whole module.

usage:
  python charlm.py train --iters 5000
  python charlm.py generate --out results/h0a_charlm.jsonl
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from common import EVAL_PROMPTS, read_jsonl, write_jsonl  # noqa: E402

CKPT = ROOT / "checkpoints" / "h0a_charlm.pt"
device = "mps" if torch.backends.mps.is_available() else "cpu"
cfg = dict(block_size=256, n_embed=384, n_head=6, n_layer=6, dropout=0.2)

train_text = (ROOT / "train_split.txt").read_text(encoding="utf-8").replace("\r", "")
val_text = (ROOT / "val_split.txt").read_text(encoding="utf-8").replace("\r", "")
chars = sorted(set(train_text + val_text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s if c in stoi]
decode = lambda l: "".join(itos[i] for i in l)


class Block(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d), nn.Dropout(p))
        self.drop, self.p = nn.Dropout(p), p

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.mlp(self.ln2(x))


class CharGPT(nn.Module):
    def __init__(self, vocab, block_size, n_embed, n_head, n_layer, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab, n_embed)
        self.pos = nn.Embedding(block_size, n_embed)
        self.blocks = nn.Sequential(*[Block(n_embed, n_head, dropout) for _ in range(n_layer)])
        self.ln_f, self.head = nn.LayerNorm(n_embed), nn.Linear(n_embed, vocab)
        self.apply(lambda m: nn.init.normal_(m.weight, 0, 0.02) if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        logits = self.head(self.ln_f(self.blocks(x)))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new, temp=0.8):
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.block_size:])
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits[:, -1] / temp, -1), 1)], 1)
        return idx


def train(iters, batch_size=64, lr=1e-3):
    torch.manual_seed(0)
    data = {"train": torch.tensor(encode(train_text)), "val": torch.tensor(encode(val_text))}

    def batch(split):
        d = data[split]
        ix = torch.randint(len(d) - cfg["block_size"] - 1, (batch_size,))
        x = torch.stack([d[i:i + cfg["block_size"]] for i in ix])
        y = torch.stack([d[i + 1:i + 1 + cfg["block_size"]] for i in ix])
        return x.to(device), y.to(device)

    model = CharGPT(len(chars), **cfg).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  device={device}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=0.1)
    warm = 200
    sched = lambda it: lr * min(1, (it + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(it, iters) / iters)))
    log, t0 = [], time.time()
    for it in range(iters + 1):
        if it % 500 == 0:
            model.eval()
            with torch.no_grad():
                ev = {s: torch.stack([model(*batch(s))[1] for _ in range(40)]).mean().item() for s in ("train", "val")}
            model.train()
            log.append({"iter": it, **ev, "min": round((time.time() - t0) / 60, 2)})
            print(log[-1], flush=True)
        if it == iters:
            break
        for g in opt.param_groups:
            g["lr"] = sched(it)
        _, loss = model(*batch("train"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    CKPT.parent.mkdir(exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": cfg, "chars": chars}, CKPT)
    out = Path(__file__).resolve().parents[1] / "results" / "h0a_trainlog.json"
    out.write_text(json.dumps(log, indent=2))


def generate(out):
    ck = torch.load(CKPT, map_location=device)
    model = CharGPT(len(ck["chars"]), **ck["cfg"]).to(device).eval()
    model.load_state_dict(ck["state"])
    torch.manual_seed(0)
    rows = []
    for r in read_jsonl(EVAL_PROMPTS):
        prompt = r["messages"][-1]["content"] + "\n\n"
        ids = torch.tensor([encode(prompt)], device=device)
        text = decode(model.generate(ids, 300)[0, ids.shape[1]:].tolist())
        rows.append({**r, "response": text.strip()})
    write_jsonl(out, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "generate"])
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "h0a_charlm.jsonl"))
    a = ap.parse_args()
    train(a.iters) if a.cmd == "train" else generate(a.out)

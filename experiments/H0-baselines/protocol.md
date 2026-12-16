# H0 — Baselines (CONFIRMATORY)

## H0a: legacy char-level model, trained properly
- Change vs legacy: fix the engineering (pre-norm, AdamW + warmup/cosine LR, MPS, 5000 iters instead of 100, safetensors-free torch.save), same data (train_split/val_split), ~10M params.
- Chat use: user message is fed as the prompt, model continues for up to 300 chars; text after the prompt is the reply.
- **Prediction**: val loss ≈ 1.4–1.6 nats/char (vs ~4.4 untrained at 100 iters); style ≥ 0.8; relevance ≈ 1–1.5; fluency ≤ 2 → composite ≈ 0.0–0.03.

## H0b: Qwen2.5-1.5B-Instruct + Shakespeare system prompt only (no fine-tuning)
- System prompt: `common.SYSTEM_PROMPT`; temp 0.7, top_p 0.9, max 256 tokens.
- **Prediction**: relevance ≥ 4, fluency ≥ 4, style 0.4–0.7 (inconsistent persona) → composite ≈ 0.3–0.5.
- Also run H0b' = Qwen2.5-0.5B-Instruct with the same prompt (prediction: lower style + relevance than 1.5B) and H0b'' = 1.5B **without** system prompt (style ≈ 0.05, sanity floor for the classifier).

## Metric (locked)
`src/score.py`: composite = style × (rel−1)/4 × (flu−1)/4 on the 100 prompts in `data/eval/eval_prompts.jsonl`; judge = Qwen2.5-7B-Instruct-4bit, temp 0.
Spot-read ≥10 samples per run.

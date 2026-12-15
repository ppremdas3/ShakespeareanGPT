# H1 + H2 — Data source and LoRA SFT (CONFIRMATORY)

Baseline to beat: run_001 H0b (Qwen2.5-1.5B-Instruct + system prompt) composite **0.2125**.
All runs: same system prompt at train and eval time, `src/train_lora.py` defaults (LoRA rank 16, scale 20, all layers,
AdamW, cosine LR 1e-4 with warmup, batch 8, prompt-masked loss), eval via `src/generate.py` + `src/score.py`.

## Data
- `synth.jsonl`: teacher (Qwen2.5-7B-4bit) replies to Dolly-pool + OASST root prompts, **filtered**: (style ≥ 0.4 OR archaic ≥ 0.03), non-empty, ends with sentence punctuation (not truncated). OR-rule because the char-ngram classifier underrates archaic replies about modern topics (topic vocabulary leaks into the style score).
- `plays.jsonl`: 3000 mined speech→reply pairs.

## Runs
| run | base | data | prediction |
|---|---|---|---|
| H2.1 | Qwen-1.5B | synth | composite ≥ 0.36 (≥ +0.15 over H0b); style ≥ 0.6; rel within 0.3 of H0b |
| H2.2 | Qwen-1.5B | plays only | style ↑ but rel ↓ (≤ 3.0): user turns are Shakespearean, not modern → H1 says synth > plays on relevance |
| H2.3 | Qwen-1.5B | synth + 0.3×plays | style ≥ H2.1, rel ≈ H2.1 → best composite |
| H2.4 | Qwen-0.5B | best mix | lower relevance than 1.5B; tests deployability trade-off |

Mechanism being tested: system-prompted persona is fragile because the instruct prior pulls factual answers back to
the default register; SFT on persona-consistent replies shifts the default register itself (Marquardt & Brule 2025).

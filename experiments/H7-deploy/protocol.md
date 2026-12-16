# H7 — Deployment (CONFIRMATORY)

Model: Qwen2.5-1.5B-Instruct + H2.1b adapter (best deployable: composite 0.459, correctness 3.03).

Steps
1. Fuse LoRA into base weights (`mlx_lm fuse`) → `fused/shakespeare-chat-1.5b-bf16`.
2. Quantise the fused model to MLX 4-bit (`mlx_lm convert -q --q-bits 4`) → `fused/shakespeare-chat-1.5b-4bit`.
3. Export fused bf16 to HF safetensors (`--de-quantize`/`--export-gguf` where supported) for llama.cpp/Ollama GGUF Q4_K_M.
4. Serve: `src/chat.py` (multi-turn CLI, streaming) and `app.py` (Gradio streaming chat UI), both using `common.SYSTEM_PROMPT`.

Predictions
- Fused bf16 reproduces adapter composite within ±0.03 (fusion is exact up to sampling noise).
- 4-bit quantised: composite within 0.03 of bf16 and correctness within 0.2; single-stream decode ≥ 30 tok/s on M4 (bf16 ≈ 2× slower); size ≈ 0.9 GB vs 3.1 GB.
- `src/chat.py` holds a coherent 5-turn conversation (manual check, transcript saved).

---
# H7.1 — Protecting the LoRA delta under quantisation (CONFIRMATORY; locked after H7 results)

H7 result: fused 4-bit (g64) loses style −0.17 vs adapter, relevance unchanged. Mechanism hypothesis: the LoRA delta is small
relative to 4-bit rounding error. Variants (all evaluated with the locked `score.py`, then `score_correctness.py`):

| id | variant | prediction (vs H2.1b adapter, composite 0.459) |
|---|---|---|
| H7.1a | fused bf16 → 8-bit (g64) | composite within 0.03 (8-bit error ≪ delta); ~1.6GB, ~60 tok/s |
| H7.1b | 4-bit base (mlx-community/Qwen2.5-1.5B-Instruct-4bit) + unquantised H2.1b adapter at runtime | style recovers to ≥ 0.60 (delta kept exact; adapter trained on bf16 base, small mismatch); ~0.9GB, ≥ 80 tok/s |
| H7.1c | QLoRA: same recipe (r8, lr 3e-5, 60 it, 511 synth) trained directly on the 4-bit base; served as 4-bit base + adapter | composite within 0.03 of H2.1b (adapter learns on the deployed weights) |

Decision rule: deploy the smallest/fastest variant whose composite is within the H2.1b bootstrap CI and correctness ≥ 2.9.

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

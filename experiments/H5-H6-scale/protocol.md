# H5 + H6 — Data scale and model size (CONFIRMATORY)

Recipe fixed from H2.1b: LoRA r8, scale 20, dropout 0.1, lr 3e-5 cosine, batch 8, all layers, prompt-masked, ~1 epoch.
Eval: locked `score.py` (composite) + `score_correctness.py`; paired bootstrap vs reference run.
Data: `synth.jsonl` = 1537 filtered teacher rows (superset of the 511 used in H2; old set saved as `synth_511.jsonl`).

| id | model | data | iters (~1 ep) | reference | prediction |
|---|---|---|---|---|---|
| H5 | Qwen2.5-1.5B | 1537 synth | 180 | H2.1b (0.459, corr 3.03) | style ↑ (≥ 0.70), composite ≥ 0.48, correctness ≥ 2.9 (more diverse prompts → less memorisation) |
| H6a | Qwen2.5-0.5B | 1537 synth | 180 | H5 | relevance −0.3 or more, correctness −0.4 or more; ~2× faster |
| H6b | Qwen2.5-3B | 1537 synth | 180 | H5 | correctness +0.3 or more, relevance ≥ H5, style ≈ H5 |

Each model is then exported at 8-bit only if it beats the deployed model (H7.1a) on composite with correctness ≥ 2.9.
Mechanism under test: style saturates with little data (H2), whereas correctness and relevance are bounded by the base model's knowledge, so they should scale with model size, not data size.

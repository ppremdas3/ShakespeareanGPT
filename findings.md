# Research Findings

## Research Question

Can we turn Shakespeare-GPT into a deployable model that converses relevantly, correctly and coherently in Shakespearean style, using only free local compute (Apple M4, 16GB)?

## Current Understanding

The legacy model failed for two reasons: engineering bugs/under-training (100 iterations, crashing chatbot) and, more fundamentally, a task mismatch — a char-level LM trained on plays has no notion of answering a user. Conversation is borrowed from a small instruct model (Qwen2.5-1.5B-Instruct); Shakespearean style is then *installed* with LoRA on a few hundred persona-consistent replies distilled from a local 7B teacher.

Three mechanisms explain the results so far:
1. **System prompts give a fragile persona.** The instruct prior pulls factual answers back to its default modern register (style 0.12 on factual prompts vs 0.41 on chit-chat). LoRA SFT moves the default register itself, so the persona holds on factual questions too (+0.25 composite, CI [+0.19, +0.30]).
2. **What the training replies *do* matters more than how Shakespearean they are.** Real play dialogue teaches authentic diction but terse, scene-bound reactions (21 words, relevance 2.3, correctness 1.9) — it teaches the model to *stop answering*. Teacher-synthesised replies are a stage-Shakespeare caricature (archaic-marker rate 0.07 vs 0.005 for play-trained output) but they answer the question, so relevance and correctness are preserved.
3. **Style is learned early and survives overfitting; factual knowledge does not.** An adapter driven to train loss 0.07 / val 3.0 matched the regularised one on style and relevance (Δ composite n.s.) but significantly lost correctness (−0.37, CI [−0.61, −0.13]); the 1-epoch adapter at lr 3e-5 preserves correctness (−0.10, n.s.). Val loss is the right early-stopping signal — for factuality, not style.

4. **An adapter's style only works on the exact weights it was trained on, and 4-bit costs facts that a style adapter cannot restore.** Fusing is lossless and 8-bit keeps both style and correctness. Fused 4-bit loses style (−0.17). Keeping the adapter *unquantised* on a 4-bit base does **not** help (−0.16), so the loss is not rounding of the delta but a mismatch between the adapter and the perturbed base it now sits on. Training the adapter on the 4-bit base (QLoRA) restores style (n.s.) but correctness falls (−0.28, sig): quantisation removes some base knowledge, and a small style adapter cannot put it back. Deploy 8-bit (1.5GB, 58 tok/s).

5. **Style is cheap and size-invariant; answer quality is bought with base-model size.** Tripling the style data (511→1537) changed nothing measurable. Across 0.5B/1.5B/3B, style is flat (0.69/0.67/0.65, all n.s.), whereas relevance (3.54/3.92/4.07), fluency and correctness (2.45/3.02/3.08) rise with size — steeply from 0.5B to 1.5B, marginally from 1.5B to 3B. The persona is a thin, easily-installed layer; what the persona *says* comes from the base model.

## Key Results

| run | model / data | composite | style | relevance | fluency | correctness* |
|---|---|---|---|---|---|---|
| run_011 H0a | legacy char-LM, fixed + trained 5000 it (10.8M) | 0.014 | 0.99 | 1.08 | 3.62 | 1.00 |
| run_001 H0b | Qwen-1.5B + system prompt | 0.212 | 0.33 | 3.83 | 4.76 | 3.13 |
| run_002 H2.1 (confirm.) | LoRA r16 lr1e-4 200it, 511 synth (overfit) | 0.433 | 0.64 | 3.81 | 4.71 | 2.76 |
| run_005 H2.1b (explor.) | LoRA r8 lr3e-5 60it, 511 synth | 0.459 | 0.66 | 3.93 | 4.76 | 3.03 |
| run_006 H2.2b (explor.) | same, 510 play pairs | 0.155 | 0.63 | 2.33 | 4.31 | 1.87 |
| run_007 H2.3b (explor.) | same, synth + 150 plays | 0.467 | 0.69 | 3.90 | 4.78 | 2.97 |
| H7 fused bf16 | H2.1b fused (2.9GB, 32 tok/s) | 0.428 | 0.63 | 3.89 | 4.78 | 2.82 |
| H7 fused 4-bit | H2.1b fused + 4-bit g64 (839MB, 101 tok/s) | 0.324 | 0.49 | 3.86 | 4.69 | 2.82 |
| run_008 H5 | 1.5B, 1537 synth rows | 0.468 | 0.67 | 3.92 | — | 3.02 |
| run_009 H6a | 0.5B, 1537 rows | 0.400 | 0.69 | 3.54 | — | 2.45 |
| run_010 H6b | 3B, 1537 rows | 0.486 | 0.65 | 4.07 | — | 3.08 |
| **H7.1a fused 8-bit (DEPLOYED)** | 1.5GB, 58 tok/s, 1.76GB peak | **0.448** | 0.63 | — | — | **3.03** |
| H7.1b 4-bit base + bf16 adapter | ~0.9GB, 79 tok/s | 0.336 | 0.50 | — | — | 2.85 |
| H7.1c QLoRA on 4-bit base | ~0.9GB, 78 tok/s | 0.436 | 0.64 | — | — | 2.75 |

*correctness = reference-based judge vs Dolly gold answers on 67 factual prompts (secondary metric, added after H2.1 exposed judge leniency; applied retroactively to all runs).
Paired bootstrap (n=100): H2.1b−H0b composite +0.246 [+0.19, +0.30]; H2.1b−H2.1 +0.025 [−0.02, +0.07]; H2.3b−H2.1b +0.009 [−0.04, +0.06].

## Patterns and Insights

- The single large lever is *LoRA on persona-consistent answers*. Hyperparameters and small data-mix changes are within noise on the composite at n=100 — but not on correctness.
- Composite alone would have picked the overfit model as "nearly as good"; a correctness axis was needed to see the cost. Multi-axis evaluation is essential for style transfer in chat.
- Authenticity vs helpfulness trade-off: the more authentic the training register (real plays), the less the model behaves like an assistant.

## Lessons and Constraints

- LoRA r16 / lr 1e-4 / scale 20 / all layers on ~460 rows memorises within ~1 epoch (val loss rises from iter ~75). r8 / lr 3e-5 / dropout 0.1 / ~1 epoch generalises (val 2.16→1.70).
- The relevance judge (Qwen-7B) is lenient on factual errors → keep the reference-based correctness check.
- Style classifier (char n-grams) partly encodes TOPIC: archaic replies about modern subjects score 0.2–0.5. Compare runs relatively; cross-check archaic rate + reading.
- 16GB: 7B-4bit teacher at batch 32 OOMs when another GPU job runs; concurrent jobs slow each other 3–5×. Run GPU jobs sequentially. Teacher throughput ≈25 tok/s (≈64 rows / 9 min).
- Wrap long jobs in `caffeinate -i -s`; Mac sleep stalled a job ~27 min.
- mlx_lm 0.32 training logs are a rich table (no "Val loss" string) — parse `^ +[0-9]+ ` rows.

- For deployment, evaluate every quantisation choice on BOTH style and correctness: each 4-bit option failed a different axis.

## Open Questions

- Does the 3B model at 8-bit keep its relevance edge after quantisation? (optional quality tier)
- Caricature vs authentic style: users may prefer more authentic diction; no human study done.
- Automatic judges are a local 7B model; a human or stronger-judge spot check would strengthen conclusions.

## Optimization Trajectory

0.212 (prompt-only) → 0.433 (first LoRA, overfit) → 0.459 (regularised) → 0.467 (with play mix, n.s.) → 0.468 (3× data, n.s.) → 0.486 (3B base; relevance/fluency sig. better). Deployed: 1.5B 8-bit, 0.448. Inflection = introducing LoRA SFT on teacher data; everything after is within noise on the composite, but regularisation recovers correctness (2.76 → 3.03).

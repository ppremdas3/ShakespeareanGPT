# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| 1 | 2026-12-15 | bootstrap | Diagnosed legacy code: char-level model trained only 100 iters, chatbot crashes (pickle.load w/o file), GPT-2 FT has pad-embedding bug. Root cause of "poor performance" for chat: no conversational data or instruction prior. Chose local-only path (M4 16GB, MLX). Moved legacy code to legacy/. |
| 2 | 2026-12-15 | bootstrap | Literature: Jhamtani'17 (Shakespearizing), Marquardt&Brule'25 (LoRA on synthetic data > system prompt for tone on 1B), TST eval surveys (style/content/fluency; LLM judges limited). Built locked eval: 100 prompts, char-ngram style clf (98.6% acc; OASST negatives added after a chatty-modern probe scored 0.53), Qwen7B-4bit judge. |
| 3 | 2026-12-15 | inner-loop | run_001 H0b Qwen2.5-1.5B-Instruct + system prompt: composite 0.2125 (style 0.33, rel 3.83, flu 4.76). Persona drops on factual Qs (dolly 0.12 vs chat 0.41). Judge missed a factual error (Bond films) → judge is lenient on facts. |
| 4 | 2026-12-15 | inner-loop | Synth: 7B-4bit teacher OOM at batch 32 (concurrent with char-LM); restarted batch 8 at ~25 tok/s. Stopped at 640 rows → 511 after filter (80%). H0a char-LM killed (GPU contention; restart later). Mac sleep stalled jobs ~27 min → now wrap in caffeinate. |
| 5 | 2026-12-15 | inner-loop | run_002 H2.1 (CONFIRMATORY) LoRA r16 lr1e-4 200it on 511 synth: severe overfit (train 0.075, val 2.16→3.0) yet composite 0.433 (+0.22 vs H0b), style 0.64, rel 3.81, flu 4.71; dolly 0.34 / chat 0.62. Spot-read: persona consistent incl. factual Qs, but hallucinations ("23 Bond films") rated rel=4 by judge → judge is not checking correctness. |
| 6 | 2026-12-15 | inner-loop | run_005 H2.1b (EXPLORATORY, r8 lr3e-5 drop0.1 60it): val 2.16→1.70 (no overfit); composite 0.459, rel 3.93. |
| 7 | 2026-12-15 | inner-loop | run_006 H2.2b plays-only: composite 0.155, rel 2.33, 21 words/reply — terse in-scene reactions. run_007 H2.3b synth+150 plays: composite 0.467 (best, n.s. vs H2.1b). |
| 8 | 2026-12-15 | inner-loop | Added secondary metric: reference-based correctness (Dolly gold, 67 prompts), applied retroactively. H0b 3.13, H2.1 2.76 (−0.37 sig), H2.1b 3.03 (n.s.), H2.3b 2.97, plays 1.87. Bootstrap CIs computed (src/bootstrap.py). |
| 9 | 2026-12-15 | outer-loop | Cycle 1. Pattern: LoRA on persona-consistent teacher answers is the only big lever (+0.25 [0.19,0.30]); style survives overfitting but correctness does not; authentic play dialogue kills helpfulness. H1, H2 supported. Direction: BROADEN — H5 data scale, H6 model size (0.5B/3B), H7 deployment with H2.1b. |
| 10 | 2026-12-16 | inner-loop | H7 deploy (CONFIRMATORY): fused bf16 composite 0.428 vs adapter 0.459 (Δ −0.03, CI [−0.07,+0.01] → fusion lossless, noise); 2.9GB, 32 tok/s, 3.15GB peak. Fused 4-bit (g64): 0.324, style −0.17 [−0.23,−0.10] sig, relevance unchanged; 839MB, 101 tok/s, 0.99GB peak. Prediction "4-bit within 0.03" REFUTED: quantisation noise erases the small LoRA delta (style) but not base abilities. |
| 11 | 2026-12-16 | inner-loop | H7 correctness: fused bf16 2.82, fused 4-bit 2.82 (coincident means; 25/67 items differ); both −0.21 vs adapter, CI includes 0 (n.s.). Quantisation harms style, not facts. |

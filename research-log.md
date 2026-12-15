# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| 1 | 2026-12-15 | bootstrap | Diagnosed legacy code: char-level model trained only 100 iters, chatbot crashes (pickle.load w/o file), GPT-2 FT has pad-embedding bug. Root cause of "poor performance" for chat: no conversational data or instruction prior. Chose local-only path (M4 16GB, MLX). Moved legacy code to legacy/. |
| 2 | 2026-12-15 | bootstrap | Literature: Jhamtani'17 (Shakespearizing), Marquardt&Brule'25 (LoRA on synthetic data > system prompt for tone on 1B), TST eval surveys (style/content/fluency; LLM judges limited). Built locked eval: 100 prompts, char-ngram style clf (98.6% acc; OASST negatives added after a chatty-modern probe scored 0.53), Qwen7B-4bit judge. |
| 3 | 2026-12-15 | inner-loop | run_001 H0b Qwen2.5-1.5B-Instruct + system prompt: composite 0.2125 (style 0.33, rel 3.83, flu 4.76). Persona drops on factual Qs (dolly 0.12 vs chat 0.41). Judge missed a factual error (Bond films) → judge is lenient on facts. |

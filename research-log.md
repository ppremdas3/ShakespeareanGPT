# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| 1 | 2026-12-15 | bootstrap | Diagnosed legacy code: char-level model trained only 100 iters, chatbot crashes (pickle.load w/o file), GPT-2 FT has pad-embedding bug. Root cause of "poor performance" for chat: no conversational data or instruction prior. Chose local-only path (M4 16GB, MLX). Moved legacy code to legacy/. |

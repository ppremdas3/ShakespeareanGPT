# Research Findings

## Research Question

Can we turn Shakespeare-GPT into a deployable model that converses relevantly and coherently in Shakespearean style, using only free local compute (Apple M4, 16GB)?

## Current Understanding

(Bootstrap) The legacy model's poor quality has two layers: (1) engineering bugs and severe under-training (100 iterations), and (2) a task mismatch — a character-level LM trained on plays can only continue text; it has no notion of a user turn or answering. Conversation requires an instruction-following prior, which is cheapest to borrow from a small pretrained instruct model and then steer stylistically.

## Key Results

- run_001 H0b (Qwen-1.5B + system prompt): composite 0.21; style 0.33, relevance 3.83, fluency 4.76. Persona holds on chit-chat (0.41) but collapses to plain modern English on factual questions (0.12).

## Patterns and Insights

_None yet._

## Lessons and Constraints

- 16GB unified memory: LoRA on ≤1.5B models in bf16 is comfortable; a 7B teacher/judge must be 4-bit.
- Style classifier (char n-grams) partly encodes TOPIC: clearly archaic replies about modern subjects (planets, neurons) score 0.2–0.5. Treat absolute style scores as conservative; compare runs relatively and cross-check with archaic-marker rate + manual reading.
- Running two GPU jobs at once on 16GB: 7B-4bit teacher at batch 32 OOMs; concurrent jobs slow each other ~3–5×. Run GPU jobs sequentially.
- Corpus is Project Gutenberg complete works; plays use `SPEAKER.` lines followed by verse → easy turn mining.

## Open Questions

- How much does a system prompt alone already achieve with a modern small instruct model?
- Is a local 7B teacher good enough at Shakespearean voice to distil from?

## Optimization Trajectory

_No runs yet._

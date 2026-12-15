# Research Findings

## Research Question

Can we turn Shakespeare-GPT into a deployable model that converses relevantly and coherently in Shakespearean style, using only free local compute (Apple M4, 16GB)?

## Current Understanding

(Bootstrap) The legacy model's poor quality has two layers: (1) engineering bugs and severe under-training (100 iterations), and (2) a task mismatch — a character-level LM trained on plays can only continue text; it has no notion of a user turn or answering. Conversation requires an instruction-following prior, which is cheapest to borrow from a small pretrained instruct model and then steer stylistically.

## Key Results

_None yet._

## Patterns and Insights

_None yet._

## Lessons and Constraints

- 16GB unified memory: LoRA on ≤1.5B models in bf16 is comfortable; a 7B teacher/judge must be 4-bit.
- Corpus is Project Gutenberg complete works; plays use `SPEAKER.` lines followed by verse → easy turn mining.

## Open Questions

- How much does a system prompt alone already achieve with a modern small instruct model?
- Is a local 7B teacher good enough at Shakespearean voice to distil from?

## Optimization Trajectory

_No runs yet._

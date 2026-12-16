# Literature survey (bootstrap, 2026-12-15)

| Paper | Key finding | Relevance |
|---|---|---|
| Jhamtani et al. 2017, "Shakespearizing Modern Language Using Copy-Enriched Seq2Seq Models" (Style-Var@EMNLP; arXiv 1707.01161; https://aclanthology.org/W17-4902/) | Modern→Shakespeare paraphrase with pointer-copy seq2seq; BLEU 31+, +6 over best baseline. Parallel data is line-level paraphrases of plays; small data offset by dictionaries of Shakespeare↔modern words. | Confirms style transfer is learnable but parallel data is scarce → motivates synthetic data from a strong teacher. Line-level parallel data is not conversational. |
| Marquardt & Brule 2025, arXiv 2507.04889 | LoRA on Llama-3.2-1B-Instruct with synthetic data beats **system prompting** for conversational tone even with ~100 samples. | Direct prior for H0b vs H2: predicts LoRA SFT > prompt-only. Small data may suffice. |
| arXiv 2511.10277 (persona NPCs) | Per-character LoRA on small models (TinyLlama, Mistral-7B) with synthetic persona data. | Same recipe; supports deployable small persona models. |
| KnowSLM, arXiv 2504.04569 | Fine-tuning best for tone; RAG best for knowledge. | Tone/style is a fine-tuning problem; knowledge comes from base model. |
| Mukherjee et al. 2025, arXiv 2502.04718; Ostheimer et al. 2023, arXiv 2308.13577; Mir et al. 2019, arXiv 1904.02295 | TST evaluated on 3 axes: style accuracy (classifier), content/relevance, fluency. LLM judges correlate better with humans than classic metrics but correlations are still limited; classifiers not comparable across papers. | Our eval = classifier style + LLM-judge relevance & fluency, with manual sample spot-checks to guard against gaming. |

## Gaps
- Little work on *conversational* (not paraphrase) Shakespearean style with small, locally-deployable models.
- Unclear whether a local mid-size teacher (7B 4-bit) produces style good enough to distil; whether mined play-dialogue helps or hurts relevance.

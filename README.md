# Shakespeare-Chat

A small, locally runnable chatbot that **answers your questions and converses in the style of William Shakespeare**. It runs entirely on an Apple-silicon Mac (developed on an M4 with 16 GB of memory), with no cloud GPU or paid API.

> **You:** How do I stay motivated when working from home?
> **Bard:** First, set thy work hours as if thou art in a forge, where thou shalt be a diligent smith, forging thy virtue and labor with a hammer of purpose. Let none intrude upon thy time, save thyself and the task at hand. Second, make thy space thy temple, clothed in silence and solitude… Fourth, take breaks as if thou art a king that must sleep, for rest is the breath of life and the fuel for thy strength.
>
> *(an unedited excerpt from the deployed model's reply on the eval set)*

This project started as a character-level GPT trained on Shakespeare's complete works, inspired by [this tutorial](https://youtu.be/UU1WVnMk4E8?si=IvGP0UIX_nxDIogz). That model could imitate Shakespearean text but could not hold a conversation. The current version takes a different approach, described below. The original code is kept in [legacy/](legacy/).

## Contents
- [How it works](#how-it-works)
- [Results](#results)
- [Quick start](#quick-start)
- [Evaluating a model](#evaluating-a-model)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Acknowledgements](#acknowledgements)

## How it works

A model trained only on plays can continue text, but it has never seen anyone ask a question and get an answer. So Shakespeare-Chat starts from a small model that already knows how to chat, and teaches it a new voice:

1. **Base model:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), a compact instruction-following model.
2. **Training data:** modern questions (from Databricks Dolly and OpenAssistant) answered in Shakespearean English by a larger local "teacher" model (Qwen2.5-7B-Instruct, 4-bit). Replies are filtered by a style classifier.
3. **Fine-tuning:** LoRA (low-rank adapters) with [MLX](https://github.com/ml-explore/mlx), using a low learning rate (3e-5) for about one epoch. Training longer makes the model memorise the replies and forget facts.
4. **Deployment:** the adapter is merged into the base model and quantised to **8-bit** (1.5 GB, about 58 tokens/s on an M4), then served by a terminal chat or a Gradio web app. 8-bit keeps both the style and the facts. 4-bit is faster but loses one or the other (see below).

## Results

All models are scored on the same 100 held-out prompts (factual questions, chit-chat, advice and multi-turn conversations):

- **Style:** probability that a reply is Shakespearean, from a character n-gram classifier.
- **Relevance and fluency:** each rated 1–5 by a local judge model.
- **Correctness:** factual accuracy against human-written reference answers.
- **Composite:** style × relevance × fluency, rescaled to 0–1.

| Model | Composite | Style | Relevance | Correctness |
|---|---|---|---|---|
| Original char-level model (bugs fixed, trained 5,000 steps) | 0.01 | 0.99 | 1.08 | 1.00 |
| Qwen-1.5B + Shakespeare system prompt (no fine-tuning) | 0.21 | 0.33 | 3.83 | 3.13 |
| LoRA, trained too long (overfit) | 0.43 | 0.64 | 3.81 | 2.76 |
| **LoRA, teacher data, 1 epoch (deployed model)** | **0.46** | **0.66** | **3.93** | **3.03** |
| LoRA on real play dialogue only | 0.16 | 0.63 | 2.33 | 1.87 |

What we learned:
- **Fine-tuning roughly doubles the score compared with prompting alone** (+0.25, 95% CI [+0.19, +0.30]). With only a system prompt, the model drops the persona when asked factual questions.
- **The training replies have to actually answer the question.** Training on real dialogue from the plays makes the model sound authentic, but it replies with short in-scene lines instead of answering.
- **Overfitting costs facts, not style.** The overfit adapter sounds just as Shakespearean but is noticeably less accurate.
- **The original model writes perfect Shakespeare but ignores you.** Even trained properly, it emits play-script text (speaker names, stage directions) whatever you ask.
- **Style is cheap; answer quality comes from the base model.** Tripling the training data changed nothing. Across 0.5B, 1.5B and 3B base models the style stays the same, while relevance and correctness rise with size: a big jump from 0.5B to 1.5B, then a small one to 3B. 1.5B is the best trade-off for a laptop.

Deployment variants of the best model (style and correctness compared with the unmerged adapter):

| Variant | Composite | Style | Correctness | Size | Speed (M4) | Memory |
|---|---|---|---|---|---|---|
| Merged, bf16 | 0.43 | 0.63 | 2.82 | 2.9 GB | 32 tok/s | 3.2 GB |
| **Merged, 8-bit (default)** | **0.45** | **0.63** | **3.03** | **1.5 GB** | **58 tok/s** | **1.8 GB** |
| Merged, 4-bit | 0.32 | 0.49 | 2.82 | 0.84 GB | 101 tok/s | 1.0 GB |
| 4-bit base + adapter trained on 4-bit (QLoRA) | 0.44 | 0.64 | 2.75 | ~0.9 GB | 78 tok/s | 1.05 GB |

- **8-bit keeps both the style and the facts.** It is the default.
- **Plain 4-bit loses the style.** An adapter trained on full-precision weights stops working once the weights it runs on are rounded to 4-bit.
- **QLoRA gets the style back, but not the facts.** Training the adapter directly on the 4-bit model restores the style, but 4-bit rounding also costs the base model some factual knowledge, which a style adapter can't restore. Use it only if memory is tight.

Full write-up: [findings.md](findings.md). Progress report with plots: [to_human/progress-002.html](to_human/progress-002.html).

## Quick start

Requirements: an Apple-silicon Mac with 16 GB of memory, Python 3.11 and [uv](https://github.com/astral-sh/uv) (`brew install uv`). About 10 GB of free disk space is needed for model downloads.

**1. Set up the environment**

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python mlx mlx-lm torch transformers datasets peft \
    scikit-learn sentence-transformers gradio matplotlib pyyaml
```

**2. Build the training data** (model weights and generated data are not stored in git, so this is a one-off step)

```bash
cd src
../.venv/bin/python build_eval_set.py     # held-out eval prompts + training prompt pool (seconds)
../.venv/bin/python style_classifier.py   # style classifier used for filtering and scoring (about 1 min)
caffeinate -i -s ../.venv/bin/python data_synth.py --n 640   # teacher writes Shakespearean replies (about 1.5 h)
../.venv/bin/python filter_synth.py       # keeps about 500 stylish, complete replies
cd ..
```

About 500 examples are enough. More data did not improve the style (see Results). `--n 2000` takes about 5 hours.

**3. Fine-tune** (about 25 minutes)

```bash
caffeinate -i -s .venv/bin/python src/train_lora.py --name bard --model mlx-community/Qwen2.5-1.5B-Instruct-bf16 \
    --mix data/sft/synth.jsonl:1.0 --iters 60 --lr 3e-5 --rank 8 --dropout 0.1
```

Aim for about one epoch: `--iters` ≈ number of training rows ÷ 8. Training longer makes the model forget facts.

**4. Merge and quantise to 8-bit** (about 1 minute)

```bash
.venv/bin/python -m mlx_lm fuse --model mlx-community/Qwen2.5-1.5B-Instruct-bf16 \
    --adapter-path checkpoints/bard/adapters --save-path fused/shakespeare-chat-1.5b-bf16
.venv/bin/python -m mlx_lm convert --hf-path fused/shakespeare-chat-1.5b-bf16 \
    --mlx-path fused/shakespeare-chat-1.5b-8bit -q --q-bits 8
```

**5. Chat**

```bash
.venv/bin/python src/chat.py   # terminal chat (/reset clears history, /quit exits)
.venv/bin/python app.py        # web UI at http://127.0.0.1:7860
```

## Evaluating a model

```bash
.venv/bin/python src/generate.py --model fused/shakespeare-chat-1.5b-8bit --out results/bard.jsonl
.venv/bin/python src/score.py results/bard.jsonl               # style, relevance, fluency, composite
.venv/bin/python src/score_correctness.py results/bard.jsonl   # factual correctness vs reference answers
.venv/bin/python src/bootstrap.py A.scores.jsonl B.scores.jsonl composite   # compare two models
```

Scoring loads the 7B judge model and takes about 10 minutes.

Tips for a 16 GB Mac: run GPU jobs one at a time (two 7B models at once run out of memory), and wrap long jobs in `caffeinate -i -s` so the Mac doesn't sleep mid-run.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Data building, training, evaluation, chat CLI |
| `app.py` | Gradio web chat |
| `experiments/` | One folder per hypothesis: protocol, code, results |
| `data/` | Eval prompts, run trajectory (generated training data is not committed) |
| `findings.md`, `research-log.md`, `research-state.yaml` | Research notes |
| `legacy/` | Original char-level GPT and GPT-2 scripts |
| `shakespeare_all_work.txt` | Complete works (Project Gutenberg) |

## Limitations

- A 1.5B model can get facts wrong, and the Shakespearean voice does not make it more accurate.
- The style is a "stage Shakespeare" (lots of thee/thou/doth) rather than the exact diction of the plays.
- The scores come from automatic judges (a local 7B model and a classifier) on 100 prompts. They are useful for comparing versions, not as absolute quality measures.

## Acknowledgements

- Original inspiration: [this tutorial](https://youtu.be/UU1WVnMk4E8?si=IvGP0UIX_nxDIogz) on building a GPT from scratch.
- Base and teacher models: [Qwen2.5](https://huggingface.co/Qwen) (0.5B, 1.5B and 7B are Apache 2.0; the 3B model used in one experiment is under the more restrictive Qwen Research License), run with [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm).
- Prompts and reference answers: [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0) and [OpenAssistant oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache 2.0).
- Shakespeare's complete works: [Project Gutenberg](https://www.gutenberg.org/ebooks/100) (public domain).
- Related work: Jhamtani et al., 2017, [*Shakespearizing Modern Language Using Copy-Enriched Sequence-to-Sequence Models*](https://aclanthology.org/W17-4902/).

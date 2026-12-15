"""Thin MLX helpers: load a chat model (optionally with LoRA adapters) and batch-generate replies."""
import time

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler


def load_chat(model, adapter=None):
    return load(model, adapter_path=adapter)


def chat_tokens(tok, messages, system=None):
    msgs = ([{"role": "system", "content": system}] if system else []) + list(messages)
    return tok.apply_chat_template(msgs, add_generation_prompt=True)


def generate_batch(model, tok, conversations, system=None, max_tokens=256, temp=0.7, top_p=0.9,
                   rep_penalty=None, seed=0, batch_size=16):
    """conversations: list of message lists. Returns (texts, tokens_per_sec)."""
    mx.random.seed(seed)
    sampler = make_sampler(temp=temp, top_p=top_p)
    procs = make_logits_processors(repetition_penalty=rep_penalty) if rep_penalty else None
    texts, ntok, t0 = [], 0, time.time()
    for i in range(0, len(conversations), batch_size):
        prompts = [chat_tokens(tok, c, system) for c in conversations[i:i + batch_size]]
        r = batch_generate(model, tok, prompts, max_tokens=max_tokens, sampler=sampler,
                           logits_processors=procs, return_token_ids=True)
        texts += [t.strip() for t in r.texts]
        ntok += sum(len(x) for x in r.token_ids)
    return texts, ntok / max(time.time() - t0, 1e-6)

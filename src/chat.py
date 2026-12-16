"""Multi-turn Shakespearean chat in the terminal (streams tokens).

usage:
  python src/chat.py                                   # fused bf16 model (default, after export)
  python src/chat.py --model mlx-community/Qwen2.5-1.5B-Instruct-bf16 --adapter checkpoints/h2_1b_q15_synth/adapters
  python src/chat.py --script turns.txt --transcript out.md   # non-interactive: one user turn per line
Commands: /reset clears history, /quit exits.
"""
import argparse
import time

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from common import ROOT, SYSTEM_PROMPT

DEFAULT_MODEL = str(ROOT / "fused" / "shakespeare-chat-1.5b-bf16")  # 4-bit loses style (H7); revisit after H7.1


class Bard:
    def __init__(self, model=DEFAULT_MODEL, adapter=None, temp=0.7, top_p=0.9, max_tokens=320, max_turns=8):
        self.model, self.tok = load(model, adapter_path=adapter)
        self.sampler = make_sampler(temp=temp, top_p=top_p)
        self.procs = make_logits_processors(repetition_penalty=1.05)
        self.max_tokens, self.max_turns = max_tokens, max_turns
        self.history = []

    def reset(self):
        self.history = []

    def stream(self, user_msg):
        """Yield reply text chunks; appends the turn to history when done."""
        self.history.append({"role": "user", "content": user_msg})
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + self.history[-2 * self.max_turns + 1:]
        prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True)
        reply, self.last_tps = "", 0.0
        for r in stream_generate(self.model, self.tok, prompt, max_tokens=self.max_tokens,
                                 sampler=self.sampler, logits_processors=self.procs):
            reply += r.text
            self.last_tps = r.generation_tps
            yield r.text
        self.history.append({"role": "assistant", "content": reply.strip()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--script", default=None, help="file with one user message per line (non-interactive)")
    ap.add_argument("--transcript", default=None)
    args = ap.parse_args()

    bard = Bard(args.model, args.adapter, temp=args.temp)
    turns = open(args.script).read().splitlines() if args.script else None
    log = []
    print("The Bard is listening. (/reset, /quit)\n")
    i = 0
    while True:
        if turns is not None:
            if i >= len(turns):
                break
            msg = turns[i]
            i += 1
            print(f"You: {msg}")
        else:
            try:
                msg = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/reset":
            bard.reset()
            print("(history cleared)\n")
            continue
        print("Bard: ", end="", flush=True)
        t0 = time.time()
        for chunk in bard.stream(msg):
            print(chunk, end="", flush=True)
        print(f"\n  [{bard.last_tps:.0f} tok/s, {time.time() - t0:.1f}s]\n")
        log.append((msg, bard.history[-1]["content"], bard.last_tps))
    if args.transcript:
        with open(args.transcript, "w") as f:
            for u, a, tps in log:
                f.write(f"**You:** {u}\n\n**Bard:** {a}\n\n_{tps:.0f} tok/s_\n\n")


if __name__ == "__main__":
    main()

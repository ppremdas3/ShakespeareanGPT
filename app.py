"""Gradio web chat for Shakespeare-Chat (streaming). Run: python app.py  → http://127.0.0.1:7860"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))
from chat import DEFAULT_MODEL, Bard  # noqa: E402

bard = Bard(DEFAULT_MODEL)


def respond(message, history):
    bard.history = [{"role": m["role"], "content": m["content"]} for m in history]
    reply = ""
    for chunk in bard.stream(message):
        reply += chunk
        yield reply


demo = gr.ChatInterface(
    respond,
    type="messages",
    title="Shakespeare-Chat",
    description="Converse with the Bard. A 1.5B model fine-tuned to answer in Early Modern English; runs locally.",
    examples=["How do I stay motivated when working from home?", "Explain what a black hole is.",
              "My best friend forgot my birthday. Should I be upset?"],
)

if __name__ == "__main__":
    demo.launch()

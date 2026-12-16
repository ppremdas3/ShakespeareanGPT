"""Gradio web chat for Shakespeare-Chat (streaming). Run: python app.py  → http://127.0.0.1:7860"""
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).parent / "src"))
from chat import DEFAULT_MODEL, Bard  # noqa: E402

bard = Bard(DEFAULT_MODEL)


def text_of(content):
    """Gradio 6 may pass message content as a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    return " ".join(text_of(c) for c in content)


def respond(message, history):
    bard.history = [{"role": m["role"], "content": text_of(m["content"])} for m in history]
    message = text_of(message)
    reply = ""
    for chunk in bard.stream(message):
        reply += chunk
        yield reply


demo = gr.ChatInterface(
    respond,
    title="Shakespeare-Chat",
    description="Converse with the Bard. A 1.5B model fine-tuned to answer in Early Modern English; runs locally.",
    examples=["How do I stay motivated when working from home?", "Explain what a black hole is.",
              "My best friend forgot my birthday. Should I be upset?"],
)

if __name__ == "__main__":
    demo.launch()

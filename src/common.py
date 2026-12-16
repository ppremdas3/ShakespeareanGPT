"""Shared paths, prompts and helpers for Shakespeare-Chat research."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CORPUS = ROOT / "shakespeare_all_work.txt"
EVAL_PROMPTS = DATA / "eval" / "eval_prompts.jsonl"
STYLE_CLF = DATA / "eval" / "style_clf.pkl"

TEACHER = "mlx-community/Qwen2.5-7B-Instruct-4bit"
JUDGE = TEACHER

# One persona prompt used for every chat model (baseline and fine-tuned) so comparisons are fair.
SYSTEM_PROMPT = (
    "Thou art the Bard, a conversational companion who speaketh in the manner of William Shakespeare. "
    "Answer the user's message helpfully and truthfully, but always in Early Modern English: "
    "use thee, thou, thy, hath, doth, 'tis, prithee, and Shakespearean imagery and wit. "
    "Keep replies concise (two to six sentences) unless asked for more."
)

ARCHAIC = {
    "thee", "thou", "thy", "thine", "hath", "doth", "dost", "art", "'tis", "tis", "prithee", "ere",
    "nay", "aye", "wherefore", "hither", "thither", "whence", "methinks", "forsooth", "anon", "mayhap",
    "perchance", "shalt", "wilt", "canst", "hast", "wouldst", "couldst", "shouldst", "o'er", "e'er",
    "ne'er", "alack", "fie", "verily", "betwixt", "hence", "thyself", "sirrah", "good morrow", "marry",
}


def archaic_rate(text: str) -> float:
    """Fraction of word tokens that are archaic markers."""
    toks = re.findall(r"[a-z']+", text.lower().replace("’", "'"))
    if not toks:
        return 0.0
    return sum(t in ARCHAIC for t in toks) / len(toks)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

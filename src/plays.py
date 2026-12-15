"""Parse the Gutenberg complete works into (speaker, speech) turns, grouped by scene."""
import re

from common import CORPUS

SPEAKER_RE = re.compile(r"^([A-Z][A-Z’' ,&\-]{1,40})\.$")
SCENE_RE = re.compile(r"^(SCENE [IVXL]+\.|ACT [IVXL]+|PROLOGUE|EPILOGUE)")


def _clean(lines):
    text = " ".join(l.strip() for l in lines if l.strip())
    text = re.sub(r"\[_.*?_\]", "", text)        # stage directions [_Exit._]
    text = re.sub(r"\s+\d+$", "", text)           # trailing line numbers in poems
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def scenes():
    """Yield lists of (speaker, speech) for each scene in the plays."""
    cur, speaker, buf = [], None, []
    with open(CORPUS, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            s = line.strip()
            if SCENE_RE.match(s):
                if speaker and buf:
                    cur.append((speaker, _clean(buf)))
                if cur:
                    yield cur
                cur, speaker, buf = [], None, []
                continue
            m = SPEAKER_RE.match(line)
            if m:
                if speaker and buf:
                    cur.append((speaker, _clean(buf)))
                speaker, buf = m.group(1).title(), []
                continue
            if speaker is not None:
                if line.startswith(" ") and s.startswith(("Enter", "Exit", "Exeunt", "[_")):
                    continue  # indented stage direction
                buf.append(line)
    if speaker and buf:
        cur.append((speaker, _clean(buf)))
    if cur:
        yield cur


def speeches(min_chars=40):
    for sc in scenes():
        for sp, t in sc:
            if len(t) >= min_chars:
                yield t

"""Build a self-contained HTML progress report in to_human/ from research-state.yaml and run outputs.

usage: python src/report.py to_human/progress-001.html
"""
import base64
import html
import io
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from common import ROOT, read_jsonl  # noqa: E402

RUNS = [  # run_id, label, scores file
    ("run_001", "H0b prompt-only", "experiments/H0-baselines/results/h0b_qwen1.5b_sys"),
    ("run_002", "H2.1 LoRA (overfit)", "experiments/H2-lora-sft/results/h2_1_q15_synth"),
    ("run_005", "H2.1b LoRA (regularised)", "experiments/H2-lora-sft/results/h2_1b_q15_synth"),
    ("run_006", "H2.2b plays-only", "experiments/H2-lora-sft/results/h2_2b_q15_plays"),
    ("run_007", "H2.3b synth+plays", "experiments/H2-lora-sft/results/h2_3b_q15_mix"),
]
SAMPLE_IDS = ["dolly-20", "hw-74", "hw-85", "mt-99"]
INK, MUTED, A, B = "#1f2328", "#6e7781", "#3b6fb6", "#c2703d"


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0d7de")


def main(out):
    summ = {rid: json.load(open(ROOT / f"{p}.summary.json")) for rid, _, p in RUNS}
    corr = {rid: json.load(open(ROOT / f"{p}.correctness.json"))["correctness_mean"] for rid, _, p in RUNS}
    labels = [l for _, l, _ in RUNS]

    fig, ax = plt.subplots(figsize=(7.5, 3))
    xs = range(len(RUNS))
    vals = [summ[r]["composite"] for r, _, _ in RUNS]
    bars = ax.bar(xs, vals, color=[MUTED, A, A, "#b8c4d0", A], width=0.6)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(list(xs), labels, rotation=12, fontsize=8)
    ax.set_ylabel("composite (style × relevance × fluency)", fontsize=8, color=MUTED)
    ax.set_ylim(0, 0.55)
    style_axes(ax)
    traj = fig_to_b64(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for (rid, lab, _), c in zip(RUNS, [MUTED, B, A, "#b8c4d0", A]):
        ax.scatter(summ[rid]["style"], corr[rid], s=60, color=c, zorder=3)
        ax.annotate(lab, (summ[rid]["style"], corr[rid]), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=INK)
    ax.set_xlabel("style (P Shakespeare)", fontsize=8, color=MUTED)
    ax.set_ylabel("factual correctness (1–5, vs reference)", fontsize=8, color=MUTED)
    ax.set_xlim(0.25, 0.85)
    ax.set_ylim(1.6, 3.4)
    style_axes(ax)
    scatter = fig_to_b64(fig)

    base = {r["id"]: r for r in read_jsonl(ROOT / f"{RUNS[0][2]}.scores.jsonl")}
    best = {r["id"]: r for r in read_jsonl(ROOT / f"{RUNS[2][2]}.scores.jsonl")}
    plays = {r["id"]: r for r in read_jsonl(ROOT / f"{RUNS[3][2]}.scores.jsonl")}
    samples = ""
    for i in SAMPLE_IDS:
        samples += f"""<div class="sample"><div class="q">“{html.escape(base[i]['prompt'])}”</div>
<div class="cols"><div><h4>Prompt-only (H0b)</h4><p>{html.escape(base[i]['response'][:420])}</p></div>
<div><h4>LoRA, teacher data (H2.1b)</h4><p>{html.escape(best[i]['response'][:420])}</p></div>
<div><h4>LoRA, play dialogue (H2.2b)</h4><p>{html.escape(plays[i]['response'][:420])}</p></div></div></div>"""

    rows = "".join(
        f"<tr><td>{rid}</td><td>{lab}</td><td>{summ[rid]['composite']:.3f}</td><td>{summ[rid]['style']:.2f}</td>"
        f"<td>{summ[rid]['relevance']:.2f}</td><td>{summ[rid]['fluency']:.2f}</td><td>{corr[rid]:.2f}</td>"
        f"<td>{summ[rid]['mean_words']:.0f}</td></tr>" for rid, lab, _ in RUNS)
    state = yaml.safe_load(open(ROOT / "research-state.yaml"))
    nxt = "".join(f"<li>{html.escape(a)}</li>" for a in state["next_actions"])

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Shakespeare-Chat Progress</title><style>
:root{{--bg:#fbfaf7;--ink:#1f2328;--muted:#6e7781;--line:#e4e1da;--card:#fff;--accent:#3b6fb6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#16171a;--ink:#e6e6e6;--muted:#9aa0a6;--line:#2c2e33;--card:#1e2024;--accent:#7aa7e8}} img{{background:#fff;border-radius:6px}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
main{{max-width:980px;margin:0 auto;padding:32px 16px 64px}} h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:36px 0 10px;border-bottom:1px solid var(--line);padding-bottom:6px}}
.sub{{color:var(--muted)}} .stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px}} .stat b{{display:block;font-size:24px;color:var(--accent)}} .stat span{{color:var(--muted);font-size:12px}}
img{{max-width:100%}} table{{width:100%;border-collapse:collapse;font-size:13px;display:block;overflow-x:auto}} th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}} th{{color:var(--muted);font-weight:600}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 18px;margin:10px 0}}
.sample{{margin:16px 0}} .q{{font-weight:600;margin-bottom:6px}} .cols{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}}
.cols>div{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px 12px;font-size:13.5px}} h4{{margin:0 0 4px;font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
</style></head><body><main>
<h1>Shakespeare-Chat — research progress #1</h1>
<div class="sub">{html.escape(state['project']['question'])}</div>
<div class="stats"><div class="stat"><b>0.21 → 0.46</b><span>composite, prompt-only → best LoRA</span></div>
<div class="stat"><b>+0.25</b><span>95% CI [+0.19, +0.30], n=100 paired</span></div>
<div class="stat"><b>3.13 → 3.03</b><span>factual correctness preserved (n.s.)</span></div>
<div class="stat"><b>5</b><span>runs · 1 outer-loop cycle</span></div></div>

<h2>What was wrong with the original model</h2>
<div class="card">The legacy char-level model trained for only 100 iterations (≈0.01 epoch), the chatbot script crashed on load, and the GPT-2 script had a padding bug. More fundamentally, a model trained only on plays can continue text but cannot <i>answer</i> anyone. The new approach borrows conversation from a small instruct model (Qwen2.5-1.5B) and installs Shakespearean style with LoRA on replies distilled from a local 7B teacher — all on this M4, free.</div>

<h2>Trajectory</h2><img src="data:image/png;base64,{traj}" alt="composite score per run">

<h2>Key finding: style survives overfitting, facts do not</h2>
<img src="data:image/png;base64,{scatter}" alt="style vs factual correctness">
<div class="card">The overfit adapter (train loss 0.07, val 3.0) matches the regularised one on style and relevance, but loses factual correctness (−0.37, CI [−0.61, −0.13]). A 1-epoch, low-LR adapter keeps the base model's knowledge. Training on genuine play dialogue makes the model sound authentic but stop answering (21 words/reply, correctness 1.9).</div>

<h2>All runs</h2><table><tr><th>run</th><th>variant</th><th>composite</th><th>style</th><th>relevance</th><th>fluency</th><th>correctness</th><th>words</th></tr>{rows}</table>

<h2>Side by side</h2>{samples}

<h2>Next</h2><div class="card"><ul>{nxt}</ul></div>
<p class="sub">Caveats: style classifier partly keys on topic words; judges are a local 7B model; n=100 prompts.</p>
</main></body></html>"""
    (ROOT / out).parent.mkdir(exist_ok=True)
    (ROOT / out).write_text(page)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "to_human/progress-001.html")

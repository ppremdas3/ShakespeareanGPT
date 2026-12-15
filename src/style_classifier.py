"""Train the Shakespeare-vs-modern style classifier used by the eval (char n-gram TF-IDF + logistic regression).

Positives: speeches from the plays. Negatives: modern Dolly responses + English OASST1 messages (instruction + conversational register).
Reports held-out accuracy and sanity probes; saves to data/eval/style_clf.pkl.
"""
import pickle
import random

from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from common import STYLE_CLF
from plays import speeches

PROBES = [
    ("Sure! Here are three tips for your job interview: research the company, practice answers, and dress well.", 0),
    ("The sky is blue because of Rayleigh scattering of sunlight by molecules in the atmosphere.", 0),
    ("Good morrow, friend! Prithee, research the house thou wouldst serve, and practise thy answers ere the day.", 1),
    ("The sky doth wear its azure cloak, for sunlight, scatter'd by the air's small motes, doth paint it so.", 1),
    ("Hey thou, lol, the sky is blue because of science stuff, OK?", None),
]


def main():
    rng = random.Random(0)
    pos = list(speeches())
    rng.shuffle(pos)
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    neg = [r["response"].strip() for r in dolly if len(r["response"].strip()) >= 40]
    # conversational modern English (both user and assistant turns) so chatty modern text is not mistaken for style
    oasst = load_dataset("OpenAssistant/oasst1", split="train")
    neg += [r["text"].strip() for r in oasst if r["lang"] == "en" and len(r["text"].strip()) >= 40]
    rng.shuffle(neg)
    n = min(len(pos), len(neg), 20000)
    # truncate long texts so length is not a shortcut feature
    X = [t[:600] for t in pos[:n] + neg[:n]]
    y = [1] * n + [0] * n
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    clf = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000),
        LogisticRegression(C=2.0, max_iter=2000),
    )
    clf.fit(Xtr, ytr)
    print(f"n per class={n}  held-out acc={clf.score(Xte, yte):.4f}")
    for t, lab in PROBES:
        print(f"  P(shakes)={clf.predict_proba([t])[0, 1]:.3f}  expected={lab}  | {t[:70]}")
    with open(STYLE_CLF, "wb") as f:
        pickle.dump(clf, f)


if __name__ == "__main__":
    main()

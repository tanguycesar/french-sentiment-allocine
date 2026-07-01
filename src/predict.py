"""Load a trained model and predict sentiment on new French text.

Usage:
    python -m src.predict "Ce film est un chef-d'oeuvre absolu !"
    python -m src.predict --model artifacts/ensemble.joblib "Nul, je me suis ennuye."
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib

from src.preprocess import clean_text

LABELS = {0: "negatif", 1: "positif"}


def load_model(path="artifacts/ensemble.joblib"):
    return joblib.load(path)


def predict(model, texts):
    cleaned = [clean_text(t) for t in texts]
    preds = model.predict(cleaned)
    out = []
    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(cleaned)[:, 1]
        for t, p, pr in zip(texts, preds, probas):
            out.append({"text": t, "label": LABELS[int(p)], "p_positive": round(float(pr), 3)})
    else:
        for t, p in zip(texts, preds):
            out.append({"text": t, "label": LABELS[int(p)]})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model", default="artifacts/ensemble.joblib")
    args = parser.parse_args()
    model = load_model(args.model)
    for r in predict(model, args.texts):
        proba = f" (p={r['p_positive']})" if "p_positive" in r else ""
        print(f"[{r['label']}]{proba} {r['text']}")


if __name__ == "__main__":
    main()

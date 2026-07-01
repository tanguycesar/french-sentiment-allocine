"""Train the base models + ensemble and evaluate them on the test set.

Usage:
    python -m src.train                 # full training set
    python -m src.train --sample 40000  # stratified subsample (faster, reproduces the repo results)
    python -m src.train --models logreg_word ensemble
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib

from src.data import load_split
from src.evaluate import evaluate_model
from src.models import build_ensemble, build_models
from src.preprocess import clean_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--models-dir", default="artifacts")
    parser.add_argument("--sample", type=int, default=None,
                        help="stratified subsample of the training set")
    parser.add_argument("--models", nargs="*", default=None,
                        help="subset of model names to train")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    models_dir = Path(args.models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    train = load_split("train", args.data_dir)
    test = load_split("test", args.data_dir)
    if args.sample:
        train = (
            train.groupby("label", group_keys=False)
            .sample(args.sample // 2, random_state=42)
            .reset_index(drop=True)
        )

    X_train = train["review"].map(clean_text)
    y_train = train["label"].to_numpy()
    X_test = test["review"].map(clean_text)
    y_test = test["label"].to_numpy()
    print(f"train: {len(X_train):,} | test: {len(X_test):,}")

    zoo = build_models()
    zoo["ensemble"] = build_ensemble()  # final model: soft-voting of the three
    if args.models:
        zoo = {k: v for k, v in zoo.items() if k in args.models}

    metrics_path = out_dir / "metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    for name, pipe in zoo.items():
        print(f"\n=== {name} ===")
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0

        y_pred = pipe.predict(X_test)
        y_proba = (
            pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
        )

        m = evaluate_model(y_test, y_pred, y_proba, n_boot=args.n_boot)
        m["fit_seconds"] = round(fit_s, 1)
        m["n_train"] = int(len(X_train))
        all_metrics[name] = m
        print(f"  accuracy={m['accuracy']['value']:.4f}  f1_macro={m['f1_macro']['value']:.4f}")

        joblib.dump(pipe, models_dir / f"{name}.joblib", compress=3)

    metrics_path.write_text(json.dumps(all_metrics, indent=2))
    print(f"\nMetrics written to {metrics_path}")


if __name__ == "__main__":
    main()

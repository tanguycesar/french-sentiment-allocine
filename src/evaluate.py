"""Evaluation utilities: metrics with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, alpha=0.05, seed=42):
    """Point estimate and percentile bootstrap CI for a metric.

    Returns (estimate, ci_low, ci_high).
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    estimate = metric_fn(y_true, y_pred)
    n = len(y_true)
    scores = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        scores[b] = metric_fn(y_true[idx], y_pred[idx])
    low, high = np.percentile(scores, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(estimate), float(low), float(high)


def evaluate_model(y_true, y_pred, y_proba=None, n_boot=1000):
    """Compute accuracy, macro-F1 and ROC-AUC, each with a 95% bootstrap CI."""
    results = {}
    acc, lo, hi = bootstrap_ci(y_true, y_pred, accuracy_score, n_boot)
    results["accuracy"] = {"value": acc, "ci95": [lo, hi]}
    f1_macro = lambda yt, yp: f1_score(yt, yp, average="macro")  # noqa: E731
    f1, lo, hi = bootstrap_ci(y_true, y_pred, f1_macro, n_boot)
    results["f1_macro"] = {"value": f1, "ci95": [lo, hi]}
    if y_proba is not None:
        auc, lo, hi = bootstrap_ci(y_true, y_proba, roc_auc_score, n_boot)
        results["roc_auc"] = {"value": auc, "ci95": [lo, hi]}
    return results


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar test: is model A significantly different from model B?

    Uses the exact binomial version on discordant pairs.
    """
    from scipy.stats import binomtest

    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    only_a = int(np.sum(a_ok & ~b_ok))
    only_b = int(np.sum(~a_ok & b_ok))
    n_disc = only_a + only_b
    p = binomtest(only_a, n_disc, 0.5).pvalue if n_disc > 0 else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": float(p)}

"""Unit tests for the sentiment pipeline. Run with: pytest -q"""

import numpy as np

from src.evaluate import bootstrap_ci, mcnemar_test
from src.models import build_ensemble, build_models
from src.preprocess import clean_text


def test_clean_text_removes_html_and_urls():
    assert clean_text("<b>Super</b> film http://x.com voir") == "Super film voir"
    assert clean_text("  trop   d'espaces  ") == "trop d'espaces"


def test_models_train_and_predict_on_toy_data():
    texts = (
        ["excellent film magnifique superbe"] * 20
        + ["nul horrible ennuyeux rate"] * 20
    )
    y = np.array([1] * 20 + [0] * 20)
    for name, pipe in build_models().items():
        pipe.fit(texts, y)
        preds = pipe.predict(["magnifique superbe", "horrible rate"])
        assert preds[0] == 1 and preds[1] == 0, f"{name} failed toy test"


def test_ensemble_trains_and_predicts():
    texts = ["excellent superbe genial"] * 20 + ["nul horrible ennuyeux"] * 20
    y = np.array([1] * 20 + [0] * 20)
    pipe = build_ensemble()
    pipe.fit(texts, y)
    assert pipe.predict(["superbe genial"])[0] == 1
    assert hasattr(pipe, "predict_proba")


def test_bootstrap_ci_brackets_estimate():
    from sklearn.metrics import accuracy_score

    y_true = np.array([0, 1] * 50)
    y_pred = y_true.copy()
    y_pred[:5] = 1 - y_pred[:5]
    est, lo, hi = bootstrap_ci(y_true, y_pred, accuracy_score, n_boot=200)
    assert lo <= est <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_mcnemar_symmetry():
    y_true = np.array([1, 1, 0, 0])
    res = mcnemar_test(y_true, [1, 1, 0, 0], [1, 0, 0, 0])
    assert res["only_a_correct"] == 1 and res["only_b_correct"] == 0

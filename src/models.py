"""Model definitions: scikit-learn pipelines for sentiment classification.

Each model is a full sklearn Pipeline (vectorizer + classifier) so that
cross-validation and inference are leak-free by construction. The final
model is a soft-voting ensemble of the three base learners.
"""

from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def word_tfidf(max_features: int = 100_000) -> TfidfVectorizer:
    """Word-level TF-IDF with uni+bigrams.

    Bigrams matter in French: they capture negation ("pas bon", "sans
    interet") that a unigram model would misread. We keep accented forms
    and do NOT remove stopwords, because words like "pas", "ne", "sans"
    carry sentiment.
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=max_features,
        min_df=5,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )


def char_tfidf(max_features: int = 50_000) -> TfidfVectorizer:
    """Character n-grams (3-4): robust to typos, common in user reviews.

    Provided as an extension (see README). Not part of the default zoo
    because it is heavier to fit and does not beat the word model here.
    """
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        max_features=max_features,
        min_df=5,
        sublinear_tf=True,
        lowercase=True,
    )


def build_models() -> dict[str, Pipeline]:
    """Return the three base models evaluated in this project."""
    return {
        "naive_bayes": Pipeline(
            [("tfidf", word_tfidf()), ("clf", MultinomialNB(alpha=0.5))]
        ),
        "logreg_word": Pipeline(
            [
                ("tfidf", word_tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=4.0, max_iter=2000, random_state=RANDOM_STATE, n_jobs=-1
                    ),
                ),
            ]
        ),
        "linear_svm": Pipeline(
            [
                ("tfidf", word_tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, random_state=RANDOM_STATE), cv=3
                    ),
                ),
            ]
        ),
    }


def build_ensemble() -> Pipeline:
    """Soft-voting ensemble of the three base models (the final model).

    All three share the same TF-IDF representation but make different
    errors, so averaging their probabilities improves accuracy.
    """
    return Pipeline(
        [
            ("tfidf", word_tfidf()),
            (
                "clf",
                VotingClassifier(
                    estimators=[
                        ("nb", MultinomialNB(alpha=0.5)),
                        (
                            "lr",
                            LogisticRegression(
                                C=4.0, max_iter=2000, random_state=RANDOM_STATE
                            ),
                        ),
                        (
                            "svm",
                            CalibratedClassifierCV(
                                LinearSVC(C=0.5, random_state=RANDOM_STATE), cv=3
                            ),
                        ),
                    ],
                    voting="soft",
                ),
            ),
        ]
    )

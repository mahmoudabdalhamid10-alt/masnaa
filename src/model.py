"""Train the served model: TF-IDF plus logistic regression, two versions."""
from __future__ import annotations

import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build(c: float = 1.0, min_df: int = 2):
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True),
        LogisticRegression(C=c, max_iter=400, random_state=7),
    )


def train(train_rows, test_rows, c: float = 1.0, min_df: int = 2):
    model = build(c=c, min_df=min_df)
    model.fit([r.text for r in train_rows], [r.label for r in train_rows])
    scores = model.predict_proba([r.text for r in test_rows])[:, 1]
    return model, float(roc_auc_score([r.label for r in test_rows], scores))


def save(model, name: str) -> str:
    path = os.path.join(HERE, "models", name)
    joblib.dump(model, path)
    return path


def load(name: str):
    return joblib.load(os.path.join(HERE, "models", name))

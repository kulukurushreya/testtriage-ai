"""
classifier.py

Root-cause classifier for test failures. Combines TF-IDF text vectors
with hand-engineered numeric features (from features.py) and trains a
RandomForestClassifier over the four failure categories:

    FLAKY, ENVIRONMENT, CODE_REGRESSION, TEST_DATA_ISSUE
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

CATEGORIES = ["FLAKY", "ENVIRONMENT", "CODE_REGRESSION", "TEST_DATA_ISSUE"]

FEATURE_ORDER = [
    "message_length",
    "stack_depth",
    "timeout_signal",
    "environment_signal",
    "data_signal",
    "flaky_signal",
]


def features_to_vector(feature_dicts: Iterable[dict]) -> np.ndarray:
    """Convert a list of feature dicts (from features.extract_features) into
    a dense numeric matrix in a fixed column order."""
    rows = []
    for f in feature_dicts:
        rows.append([f.get(name, 0) for name in FEATURE_ORDER])
    return np.array(rows, dtype=float)


class FailureClassifier:
    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
        )
        self._fitted = False

    def _combine(self, text_vectors, numeric_features: np.ndarray):
        return hstack([text_vectors, csr_matrix(numeric_features)])

    def fit(self, text_vectors, numeric_features: np.ndarray, labels: list):
        X = self._combine(text_vectors, numeric_features)
        self.model.fit(X, labels)
        self._fitted = True
        return self

    def evaluate(self, text_vectors, numeric_features: np.ndarray, labels: list) -> str:
        X = self._combine(text_vectors, numeric_features)
        preds = self.model.predict(X)
        return classification_report(labels, preds, zero_division=0)

    def predict(self, text_vectors, numeric_features: np.ndarray):
        if not self._fitted:
            raise RuntimeError("Classifier must be fit before predict()")
        X = self._combine(text_vectors, numeric_features)
        return self.model.predict(X)

    def predict_proba(self, text_vectors, numeric_features: np.ndarray):
        if not self._fitted:
            raise RuntimeError("Classifier must be fit before predict_proba()")
        X = self._combine(text_vectors, numeric_features)
        proba = self.model.predict_proba(X)
        return dict(zip(self.model.classes_, proba[0])) if proba.shape[0] == 1 else proba

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
        self._fitted = True

    @classmethod
    def load(cls, path: str) -> "FailureClassifier":
        instance = cls()
        instance.model = joblib.load(path)
        instance._fitted = True
        return instance


def train_test_split_data(texts, features, labels, test_size=0.2, random_state=42):
    return train_test_split(
        texts, features, labels, test_size=test_size,
        random_state=random_state, stratify=labels
    )

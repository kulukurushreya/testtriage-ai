"""
embedder.py

Thin wrapper around scikit-learn's TfidfVectorizer so the rest of the
codebase doesn't need to know the vectorization strategy. Swapping this
out for sentence-transformer embeddings later only requires changes here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer


class LogEmbedder:
    def __init__(self, max_features: int = 2000):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self._fitted = False

    def fit(self, texts: Iterable[str]) -> "LogEmbedder":
        self.vectorizer.fit(texts)
        self._fitted = True
        return self

    def transform(self, texts: Iterable[str]):
        if not self._fitted:
            raise RuntimeError("Embedder must be fit before transform()")
        return self.vectorizer.transform(texts)

    def fit_transform(self, texts: Iterable[str]):
        result = self.vectorizer.fit_transform(texts)
        self._fitted = True
        return result

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, path)

    @classmethod
    def load(cls, path: str) -> "LogEmbedder":
        instance = cls()
        instance.vectorizer = joblib.load(path)
        instance._fitted = True
        return instance

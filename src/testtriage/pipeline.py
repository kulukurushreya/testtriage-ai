"""
pipeline.py

High-level orchestration: given raw log text, produce a full triage report
(predicted category, confidence, and similar historical failures).

This is the module both the CLI (scripts/analyze_failure.py) and the
Flask API (app.py) call into, so there's a single source of truth for
"what does analyzing a failure mean."
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from .log_parser import parse_log_text
from .features import extract_features
from .embedder import LogEmbedder
from .classifier import FailureClassifier, features_to_vector
from .clustering import find_similar_failures

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models"
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "sample_logs" / "failures.csv"


class TestTriagePipeline:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, data_path: Path = DEFAULT_DATA_PATH):
        self.model_dir = Path(model_dir)
        self.data_path = Path(data_path)
        self.embedder: Optional[LogEmbedder] = None
        self.classifier: Optional[FailureClassifier] = None
        self.corpus_vectors = None
        self.corpus_records = None

    def load(self) -> "TestTriagePipeline":
        """Load trained embedder + classifier + historical corpus for similarity search."""
        self.embedder = LogEmbedder.load(str(self.model_dir / "embedder.joblib"))
        self.classifier = FailureClassifier.load(str(self.model_dir / "classifier.joblib"))

        df = pd.read_csv(self.data_path)
        self.corpus_records = df.to_dict(orient="records")
        self.corpus_vectors = self.embedder.transform(df["log_text"].tolist())
        return self

    def analyze(self, raw_log_text: str, top_k: int = 3) -> dict:
        """
        Run the full triage pipeline on a single raw log string.

        Returns a JSON-serializable dict report.
        """
        if self.embedder is None or self.classifier is None:
            raise RuntimeError("Pipeline not loaded. Call .load() first (or train models).")

        parsed = parse_log_text(raw_log_text)
        feats = extract_features(parsed)

        text_vector = self.embedder.transform([raw_log_text])
        numeric_vector = features_to_vector([feats])

        proba_dict = self.classifier.predict_proba(text_vector, numeric_vector)
        predicted_category = max(proba_dict, key=proba_dict.get)
        confidence = proba_dict[predicted_category]

        similar = find_similar_failures(
            text_vector, self.corpus_vectors, self.corpus_records, top_k=top_k
        )

        return {
            "test_name": parsed.test_name,
            "exception_type": parsed.exception_type,
            "message": parsed.message,
            "predicted_category": predicted_category,
            "confidence": round(float(confidence), 4),
            "all_probabilities": {k: round(float(v), 4) for k, v in proba_dict.items()},
            "similar_historical_failures": [
                {
                    "test_name": rec.get("test_name"),
                    "category": rec.get("category"),
                    "message": rec.get("log_text", "")[:120],
                    "similarity": round(score, 4),
                }
                for rec, score in similar
            ],
        }

    def analyze_to_json(self, raw_log_text: str, top_k: int = 3) -> str:
        return json.dumps(self.analyze(raw_log_text, top_k=top_k), indent=2)

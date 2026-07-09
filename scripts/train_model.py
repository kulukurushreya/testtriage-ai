"""
train_model.py

Trains the LogEmbedder + FailureClassifier on data/sample_logs/failures.csv
and saves both to models/. Prints a held-out classification report so you
have real metrics to quote (e.g. in your README / resume bullet).

Usage:
    python scripts/train_model.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from testtriage.log_parser import parse_log_text
from testtriage.features import extract_features
from testtriage.embedder import LogEmbedder
from testtriage.classifier import (
    FailureClassifier,
    features_to_vector,
    train_test_split_data,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_logs" / "failures.csv"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def main():
    if not DATA_PATH.exists():
        print(f"No dataset found at {DATA_PATH}.")
        print("Run scripts/generate_sample_data.py first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} labeled failure records.")

    texts = df["log_text"].tolist()
    labels = df["category"].tolist()

    feature_dicts = []
    for text in texts:
        parsed = parse_log_text(text)
        feature_dicts.append(extract_features(parsed))

    train_texts, test_texts, train_feats, test_feats, train_labels, test_labels = \
        train_test_split_data(texts, feature_dicts, labels, test_size=0.25)

    embedder = LogEmbedder()
    train_vectors = embedder.fit_transform(train_texts)
    test_vectors = embedder.transform(test_texts)

    train_numeric = features_to_vector(train_feats)
    test_numeric = features_to_vector(test_feats)

    classifier = FailureClassifier()
    classifier.fit(train_vectors, train_numeric, train_labels)

    print("\n=== Held-out evaluation ===")
    print(classifier.evaluate(test_vectors, test_numeric, test_labels))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    embedder.save(str(MODEL_DIR / "embedder.joblib"))
    classifier.save(str(MODEL_DIR / "classifier.joblib"))
    print(f"Saved trained embedder + classifier to {MODEL_DIR}/")


if __name__ == "__main__":
    main()

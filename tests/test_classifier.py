import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from testtriage.embedder import LogEmbedder
from testtriage.classifier import FailureClassifier, features_to_vector
from testtriage.log_parser import parse_log_text
from testtriage.features import extract_features


TRAIN_LOGS = {
    "FLAKY": [
        "StaleElementReferenceException: element is not attached to the page document, intermittent",
        "TimeoutException: element not found, sometimes takes longer under load, retry helped",
    ],
    "ENVIRONMENT": [
        "ConnectionError: Connection refused, Docker container unreachable, network issue",
        "OSError: Connection refused, Selenium grid out of memory, container unreachable",
    ],
    "CODE_REGRESSION": [
        "AssertionError: assert 500 == 200, backend raised NullPointerException after deploy",
        "AttributeError: NoneType has no attribute get, regression in latest commit",
    ],
    "TEST_DATA_ISSUE": [
        "KeyError: user_id, test fixture missing expected column, schema mismatch",
        "AssertionError: assert 15 == 0, test database appears empty, missing seed data",
    ],
}


def _build_training_set():
    texts, labels = [], []
    for category, examples in TRAIN_LOGS.items():
        for text in examples:
            texts.append(text)
            labels.append(category)
    return texts, labels


def test_classifier_trains_and_predicts_known_category():
    texts, labels = _build_training_set()
    feature_dicts = [extract_features(parse_log_text(t)) for t in texts]

    embedder = LogEmbedder()
    vectors = embedder.fit_transform(texts)
    numeric = features_to_vector(feature_dicts)

    clf = FailureClassifier(n_estimators=50)
    clf.fit(vectors, numeric, labels)

    query = "ConnectionError: Connection refused, container unreachable, docker network issue"
    query_feats = extract_features(parse_log_text(query))
    query_vector = embedder.transform([query])
    query_numeric = features_to_vector([query_feats])

    proba = clf.predict_proba(query_vector, query_numeric)
    predicted = max(proba, key=proba.get)

    assert predicted == "ENVIRONMENT"


def test_classifier_raises_before_fit():
    clf = FailureClassifier()
    embedder = LogEmbedder()
    texts, _ = _build_training_set()
    embedder.fit(texts)
    vector = embedder.transform([texts[0]])
    numeric = features_to_vector([extract_features(parse_log_text(texts[0]))])

    try:
        clf.predict(vector, numeric)
        assert False, "Expected RuntimeError"
    except RuntimeError:
        pass

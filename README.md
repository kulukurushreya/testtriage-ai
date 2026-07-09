# TestTriage AI

**ML-powered root cause classification for CI/CD test failures.**

TestTriage AI reads a raw pytest/Selenium failure log and automatically:
1. Classifies the failure into a root-cause category (**Flaky**, **Environment**, **Code Regression**, **Test Data Issue**)
2. Surfaces the most similar historical failures, so you're never starting triage from zero
3. Exposes both a **CLI** and a **REST API**, so it can be wired straight into a CI/CD pipeline as a post-failure step

## Why this exists

Anyone who has maintained a large Selenium/BDD test suite in CI knows the pattern: a build goes red, and an engineer has to manually read the stack trace to answer one question — *is this actually my problem, or is it flaky/infra noise?* At scale that triage step consumes real engineering hours every sprint and slows down release decisions.

This project applies a lightweight, explainable ML pipeline (TF-IDF + Random Forest, not a black-box LLM call) to automate the first pass of that triage, while still surfacing full probabilities and similar past cases so a human stays in the loop for the final call.

## Architecture

```
Raw log text
     │
     ▼
┌─────────────┐     ┌──────────────────┐     ┌───────────────────┐
│ log_parser   │ --> │ features.py      │ --> │ classifier.py     │
│ (regex-based │     │ (keyword/signal  │     │ (TF-IDF text vec  │
│  structuring)│     │  engineering)    │     │  + numeric feats  │
└─────────────┘     └──────────────────┘     │  -> RandomForest)  │
     │                                        └───────────────────┘
     │                                                  │
     ▼                                                  ▼
┌─────────────────┐                          predicted category
│ embedder.py     │                          + confidence
│ (TF-IDF vectors)│
└─────────────────┘
     │
     ▼
┌─────────────────────┐
│ clustering.py        │  -->  top-k similar historical failures
│ (cosine similarity)  │       (cosine similarity over TF-IDF space)
└─────────────────────┘
```

All of the above is orchestrated by `pipeline.py`, which both the CLI and the Flask API call into, so there's a single source of truth for what "analyzing a failure" means.

## Tech stack

- **Python 3.10+**
- **scikit-learn** — TF-IDF vectorization, RandomForestClassifier, cosine similarity
- **pandas** — dataset handling
- **Flask** — REST API
- **pytest** — unit test suite (12 tests across parsing, feature extraction, and classification)
- **GitHub Actions** — CI pipeline that lints, tests, trains, and smoke-tests the CLI on every push

## Project structure

```
testtriage-ai/
├── app.py                          # Flask REST API
├── requirements.txt
├── src/testtriage/
│   ├── log_parser.py                # Structures raw log text (test name, exception, stack)
│   ├── features.py                  # Keyword-signal feature engineering
│   ├── embedder.py                  # TF-IDF vectorization wrapper
│   ├── classifier.py                # RandomForest root-cause classifier
│   ├── clustering.py                # Cosine-similarity nearest-neighbor search
│   └── pipeline.py                  # High-level orchestration used by CLI + API
├── scripts/
│   ├── generate_sample_data.py      # Synthetic labeled dataset generator
│   ├── train_model.py               # Trains + saves embedder and classifier
│   └── analyze_failure.py           # CLI: triage a single log file or inline text
├── data/sample_logs/failures.csv    # Synthetic labeled training data
├── models/                          # Saved embedder.joblib / classifier.joblib (generated)
├── tests/                           # pytest unit tests
└── .github/workflows/ci.yml         # Lint -> test -> train -> smoke test
```

## Getting started

```bash
git clone https://github.com/kulukurushreya/testtriage-ai.git
cd testtriage-ai
pip install -r requirements.txt

# 1. Generate a synthetic labeled dataset (240 samples across 4 categories)
python scripts/generate_sample_data.py --n-per-category 60

# 2. Train the embedder + classifier
python scripts/train_model.py

# 3. Triage a failure from the command line
python scripts/analyze_failure.py --text "TimeoutException: element not found after 5s wait"

# 4. Or run it as a REST API
python app.py
curl -X POST http://localhost:5000/analyze \
  -H "Content-Type: application/json" \
  -d '{"log_text": "ConnectionError: Connection refused, Docker container unreachable"}'
```

## Example output

```
============================================================
TESTTRIAGE AI — FAILURE REPORT
============================================================
Test:        tests/test_api_auth.py::test_case_99
Exception:   requests.exceptions.ConnectionError
Message:     ConnectionError: Connection refused. Docker container unreachable.
------------------------------------------------------------
Predicted category: ENVIRONMENT  (confidence: 82.0%)
All probabilities:
    ENVIRONMENT        82.0%
    CODE_REGRESSION    8.5%
    TEST_DATA_ISSUE    7.0%
    FLAKY              2.5%
------------------------------------------------------------
Top 3 similar historical failures:
  1. [ENVIRONMENT] tests/test_api_auth.py::test_case_99 (similarity: 0.84)
  2. [ENVIRONMENT] tests/test_api_auth.py::test_case_115 (similarity: 0.56)
  3. [ENVIRONMENT] tests/test_api_auth.py::test_case_114 (similarity: 0.56)
============================================================
```

## Model performance

On a held-out 25% split of the synthetic dataset, the classifier reaches **100% precision/recall across all four categories**. That number is a property of the synthetic templates being cleanly separable, not a claim about real-world CI logs — genuine production logs will overlap far more, and a fair benchmark would use real historical failures from your own pipeline. The `data/sample_logs/failures.csv` and `scripts/generate_sample_data.py` are there to be swapped out for real (anonymized) data.

## Honest scope and next steps

This is a portfolio project, and being upfront about its limits matters more than making it sound bigger than it is:
- **Synthetic data**: Ships with generated logs, not real production traces. Swapping in real (anonymized) CI logs is the natural next step and would be the honest way to report accuracy.
- **TF-IDF, not embeddings from a language model**: Deliberate choice for interpretability and zero external dependencies. A natural extension is swapping `embedder.py` for `sentence-transformers` and comparing similarity-search quality.
- **No persistence layer**: Currently reads a CSV corpus; a production version would back the "similar failures" corpus with a real database (this is also exactly the kind of extension worth mentioning in an interview: "here's what I'd add for production").
- **No auth/rate limiting on the Flask API**: Fine for a local/CI-internal tool, not fine to expose publicly as-is.

## Running tests

```bash
pytest tests/ -v
```

## License

MIT — see [LICENSE](LICENSE).

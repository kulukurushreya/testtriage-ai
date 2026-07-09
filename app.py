"""
app.py

Minimal Flask REST API exposing TestTriage AI, so it can be dropped into
a CI/CD pipeline as a post-failure hook (e.g. a GitHub Actions step that
POSTs failing test logs here and comments the triage result on the PR).

Endpoints
---------
GET  /health           -> liveness check
POST /analyze           -> body: {"log_text": "..."} -> triage report JSON

Run locally:
    python app.py
Then:
    curl -X POST http://localhost:5000/analyze \\
        -H "Content-Type: application/json" \\
        -d '{"log_text": "TimeoutException: element not found after 5s wait"}'
"""

import sys
from pathlib import Path

from flask import Flask, jsonify, request

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from testtriage.pipeline import TestTriagePipeline

app = Flask(__name__)

# Load models once at startup rather than per-request.
pipeline = None


def get_pipeline() -> TestTriagePipeline:
    global pipeline
    if pipeline is None:
        pipeline = TestTriagePipeline().load()
    return pipeline


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/analyze", methods=["POST"])
def analyze():
    payload = request.get_json(silent=True) or {}
    log_text = payload.get("log_text")

    if not log_text or not log_text.strip():
        return jsonify({"error": "Request body must include non-empty 'log_text'"}), 400

    try:
        report = get_pipeline().analyze(log_text, top_k=payload.get("top_k", 3))
    except RuntimeError as e:
        return jsonify({"error": str(e), "hint": "Have you run scripts/train_model.py yet?"}), 503

    return jsonify(report)


if __name__ == "__main__":
    app.run(debug=True, port=5000)

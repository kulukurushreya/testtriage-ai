"""
features.py

Turns a ParsedLog into a feature dictionary that captures signal useful
for root-cause classification, beyond just the raw text (which the
TF-IDF embedder already handles separately).
"""

from __future__ import annotations

from .log_parser import ParsedLog

TIMEOUT_KEYWORDS = ("timeout", "timed out", "wait", "element not found", "stale element")
ENV_KEYWORDS = ("connection refused", "econnrefused", "dns", "network", "unreachable",
                "docker", "container", "permission denied", "disk", "out of memory", "oom")
DATA_KEYWORDS = ("assert", "expected", "mismatch", "null", "none", "keyerror",
                 "missing column", "schema", "fixture")
FLAKY_KEYWORDS = ("intermittent", "retry", "race condition", "flaky", "sometimes")


def _keyword_hit_count(text: str, keywords: tuple) -> int:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def extract_features(parsed: ParsedLog) -> dict:
    """
    Returns a flat dict of numeric/categorical features describing the
    failure. These are combined with TF-IDF text vectors at training time.
    """
    full_text = f"{parsed.message} {parsed.raw_text}"

    return {
        "exception_type": parsed.exception_type,
        "message_length": len(parsed.message),
        "stack_depth": parsed.stack_signature.count("->") + (
            0 if parsed.stack_signature == "no_stack_trace" else 1
        ),
        "timeout_signal": _keyword_hit_count(full_text, TIMEOUT_KEYWORDS),
        "environment_signal": _keyword_hit_count(full_text, ENV_KEYWORDS),
        "data_signal": _keyword_hit_count(full_text, DATA_KEYWORDS),
        "flaky_signal": _keyword_hit_count(full_text, FLAKY_KEYWORDS),
    }

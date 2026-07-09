"""
log_parser.py

Parses raw pytest / Selenium style test failure logs into a structured
dictionary of fields that downstream feature extraction and classification
can consume.

Designed to be tolerant of messy real-world logs: if a field can't be found,
it falls back to a sensible default rather than raising.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict


# Common exception / error class names we expect to see in test logs.
KNOWN_EXCEPTION_PATTERN = re.compile(
    r"(?P<exception>[A-Za-z_][A-Za-z0-9_\.]*(?:Error|Exception|Timeout|Failure))"
)

TEST_NAME_PATTERN = re.compile(
    r"(?:FAILED|ERROR)\s+(?P<test_name>[\w/\.]+::[\w_\[\]\-]+)"
)

STACK_LINE_PATTERN = re.compile(r"^\s*File \"(?P<file>[^\"]+)\", line (?P<line>\d+)")


@dataclass
class ParsedLog:
    test_name: str
    exception_type: str
    message: str
    stack_signature: str
    raw_text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _extract_test_name(text: str) -> str:
    match = TEST_NAME_PATTERN.search(text)
    if match:
        return match.group("test_name")
    return "unknown_test"


def _extract_exception_type(text: str) -> str:
    matches = KNOWN_EXCEPTION_PATTERN.findall(text)
    if matches:
        # Prefer the last exception mentioned - typically the root cause in
        # a chained traceback ("During handling of the above exception...").
        return matches[-1]
    return "UnknownError"


def _extract_message(text: str, exception_type: str) -> str:
    """
    Pulls the line containing the exception type as the human-readable
    failure message, e.g. 'TimeoutException: Element not found after 30s'.
    """
    for line in text.splitlines():
        if exception_type in line:
            return line.strip()
    # fallback: first non-empty line
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def _extract_stack_signature(text: str) -> str:
    """
    Builds a compact 'signature' of the stack trace using just filenames,
    ignoring line numbers (which change often and aren't useful for
    similarity matching between failures).
    """
    files = []
    for line in text.splitlines():
        match = STACK_LINE_PATTERN.search(line)
        if match:
            files.append(match.group("file").split("/")[-1])
    return " -> ".join(files) if files else "no_stack_trace"


def parse_log_text(text: str) -> ParsedLog:
    """
    Parse a raw log/traceback string into structured fields.

    Parameters
    ----------
    text: raw log text (e.g. captured stdout from a failed pytest run)

    Returns
    -------
    ParsedLog
    """
    if not text or not text.strip():
        raise ValueError("Cannot parse empty log text")

    exception_type = _extract_exception_type(text)
    return ParsedLog(
        test_name=_extract_test_name(text),
        exception_type=exception_type,
        message=_extract_message(text, exception_type),
        stack_signature=_extract_stack_signature(text),
        raw_text=text,
    )


def parse_log_file(path: str) -> ParsedLog:
    with open(path, "r", encoding="utf-8") as f:
        return parse_log_text(f.read())

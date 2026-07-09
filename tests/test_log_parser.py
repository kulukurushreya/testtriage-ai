import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from testtriage.log_parser import parse_log_text


SAMPLE_TIMEOUT_LOG = """FAILED tests/test_login.py::test_case_1 - TimeoutException
Traceback (most recent call last):
  File "tests/test_login.py", line 42, in test_case_1
    WebDriverWait(driver, 5).until(EC.presence_of_element_located((By.ID, "submit-btn")))
selenium.common.exceptions.TimeoutException: element not found after 5s wait"""


def test_parse_log_text_extracts_test_name():
    parsed = parse_log_text(SAMPLE_TIMEOUT_LOG)
    assert parsed.test_name == "tests/test_login.py::test_case_1"


def test_parse_log_text_extracts_exception_type():
    parsed = parse_log_text(SAMPLE_TIMEOUT_LOG)
    assert "Timeout" in parsed.exception_type


def test_parse_log_text_extracts_message():
    parsed = parse_log_text(SAMPLE_TIMEOUT_LOG)
    assert "element not found" in parsed.message.lower()


def test_parse_log_text_extracts_stack_signature():
    parsed = parse_log_text(SAMPLE_TIMEOUT_LOG)
    assert "test_login.py" in parsed.stack_signature


def test_parse_log_text_raises_on_empty_input():
    with pytest.raises(ValueError):
        parse_log_text("")


def test_parse_log_text_handles_missing_test_name_gracefully():
    parsed = parse_log_text("Some random error text with no structured format")
    assert parsed.test_name == "unknown_test"

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from testtriage.log_parser import parse_log_text
from testtriage.features import extract_features


TIMEOUT_LOG = """FAILED tests/test_login.py::test_case_1 - TimeoutException
Traceback (most recent call last):
  File "tests/test_login.py", line 42, in test_case_1
    WebDriverWait(driver, 5).until(EC.presence_of_element_located((By.ID, "submit-btn")))
selenium.common.exceptions.TimeoutException: element not found after 5s wait, sometimes takes longer"""

ENV_LOG = """ERROR tests/test_api_auth.py::test_case_9 - ConnectionError
Traceback (most recent call last):
  File "tests/test_api_auth.py", line 88, in test_case_9
    response = requests.get(url, timeout=10)
requests.exceptions.ConnectionError: Connection refused. Docker container unreachable."""


def test_extract_features_returns_expected_keys():
    parsed = parse_log_text(TIMEOUT_LOG)
    feats = extract_features(parsed)
    expected_keys = {
        "exception_type", "message_length", "stack_depth",
        "timeout_signal", "environment_signal", "data_signal", "flaky_signal",
    }
    assert expected_keys.issubset(feats.keys())


def test_extract_features_detects_timeout_signal():
    parsed = parse_log_text(TIMEOUT_LOG)
    feats = extract_features(parsed)
    assert feats["timeout_signal"] > 0


def test_extract_features_detects_environment_signal():
    parsed = parse_log_text(ENV_LOG)
    feats = extract_features(parsed)
    assert feats["environment_signal"] > 0


def test_extract_features_message_length_positive():
    parsed = parse_log_text(TIMEOUT_LOG)
    feats = extract_features(parsed)
    assert feats["message_length"] > 0

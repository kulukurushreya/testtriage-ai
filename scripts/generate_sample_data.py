"""
generate_sample_data.py

Generates a synthetic but realistic dataset of labeled test failure logs
so the repo is runnable end-to-end without needing access to real,
proprietary CI logs. Templates are modeled on common pytest/Selenium
failure patterns.

Usage:
    python scripts/generate_sample_data.py --n-per-category 60
"""

import argparse
import random
from pathlib import Path

import pandas as pd

random.seed(42)

TEST_MODULES = [
    "test_login", "test_checkout", "test_signal_dashboard", "test_train_scheduler",
    "test_api_auth", "test_report_export", "test_diagnostics_panel", "test_user_profile",
]

FLAKY_TEMPLATES = [
    """FAILED tests/{module}.py::{test} - StaleElementReferenceException
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    element.click()
selenium.common.exceptions.StaleElementReferenceException: stale element reference: element is not attached to the page document
Note: this test passed on retry, appears intermittent (race condition in DOM render).""",

    """FAILED tests/{module}.py::{test} - TimeoutException
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    WebDriverWait(driver, 5).until(EC.presence_of_element_located((By.ID, "{elem_id}")))
selenium.common.exceptions.TimeoutException: element not found after 5s wait, sometimes takes longer under load.""",
]

ENVIRONMENT_TEMPLATES = [
    """ERROR tests/{module}.py::{test} - ConnectionError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    response = requests.get(url, timeout=10)
requests.exceptions.ConnectionError: HTTPConnectionPool: Connection refused. Docker container '{module}-svc' appears unreachable.""",

    """ERROR tests/{module}.py::{test} - OSError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    driver = webdriver.Remote(command_executor=grid_url)
OSError: [Errno 111] Connection refused: Selenium grid container out of memory (OOM), network unreachable.""",
]

REGRESSION_TEMPLATES = [
    """FAILED tests/{module}.py::{test} - AssertionError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    assert response.status_code == 200
AssertionError: assert 500 == 200. Expected success response, backend raised NullPointerException after latest deploy.""",

    """FAILED tests/{module}.py::{test} - AttributeError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    result = payload["scheduleId"]
AttributeError: 'NoneType' object has no attribute 'get'. Regression introduced in latest commit to scheduler module.""",
]

DATA_ISSUE_TEMPLATES = [
    """FAILED tests/{module}.py::{test} - KeyError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    user_id = fixture_data["user_id"]
KeyError: 'user_id'. Test fixture missing expected column, schema mismatch in seed data.""",

    """FAILED tests/{module}.py::{test} - AssertionError
Traceback (most recent call last):
  File "tests/{module}.py", line {line}, in {test}
    assert expected_count == actual_count
AssertionError: assert 15 == 0. Test database appears empty, missing seed/fixture data for this environment.""",
]

TEMPLATE_MAP = {
    "FLAKY": FLAKY_TEMPLATES,
    "ENVIRONMENT": ENVIRONMENT_TEMPLATES,
    "CODE_REGRESSION": REGRESSION_TEMPLATES,
    "TEST_DATA_ISSUE": DATA_ISSUE_TEMPLATES,
}


def generate_row(category: str, idx: int) -> dict:
    template = random.choice(TEMPLATE_MAP[category])
    module = random.choice(TEST_MODULES)
    test = f"test_case_{idx}"
    line = random.randint(20, 300)
    elem_id = random.choice(["submit-btn", "user-table", "status-badge", "confirm-modal"])

    log_text = template.format(module=module, test=test, line=line, elem_id=elem_id)

    return {
        "id": idx,
        "test_name": f"tests/{module}.py::{test}",
        "log_text": log_text,
        "category": category,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic labeled test-failure logs.")
    parser.add_argument(
        "--n-per-category", type=int, default=60,
        help="Number of synthetic samples per category",
    )
    parser.add_argument(
        "--out", type=str, default="data/sample_logs/failures.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    rows = []
    idx = 0
    for category in TEMPLATE_MAP:
        for _ in range(args.n_per_category):
            rows.append(generate_row(category, idx))
            idx += 1

    random.shuffle(rows)
    df = pd.DataFrame(rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} synthetic failure records to {out_path}")
    print(df["category"].value_counts())


if __name__ == "__main__":
    main()

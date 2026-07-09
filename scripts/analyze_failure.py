"""
analyze_failure.py

CLI entry point: given a raw log file or inline text, prints a full
triage report (predicted root cause, confidence, similar past failures).

Usage:
    python scripts/analyze_failure.py --file sample.log
    python scripts/analyze_failure.py --text "TimeoutException: element not found..."
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from testtriage.pipeline import TestTriagePipeline


def main():
    parser = argparse.ArgumentParser(description="Triage a test failure log using TestTriage AI.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="Path to a raw log/traceback text file")
    group.add_argument("--text", type=str, help="Raw log text passed inline")
    parser.add_argument("--top-k", type=int, default=3, help="Number of similar failures to show")
    args = parser.parse_args()

    if args.file:
        raw_text = Path(args.file).read_text(encoding="utf-8")
    else:
        raw_text = args.text

    pipeline = TestTriagePipeline().load()
    report = pipeline.analyze(raw_text, top_k=args.top_k)

    print("=" * 60)
    print("TESTTRIAGE AI — FAILURE REPORT")
    print("=" * 60)
    print(f"Test:        {report['test_name']}")
    print(f"Exception:   {report['exception_type']}")
    print(f"Message:     {report['message']}")
    print("-" * 60)
    print(f"Predicted category: {report['predicted_category']}  "
          f"(confidence: {report['confidence']:.1%})")
    print("All probabilities:")
    for cat, prob in sorted(report["all_probabilities"].items(), key=lambda x: -x[1]):
        print(f"    {cat:<18} {prob:.1%}")
    print("-" * 60)
    print(f"Top {len(report['similar_historical_failures'])} similar historical failures:")
    for i, sim in enumerate(report["similar_historical_failures"], 1):
        print(f"  {i}. [{sim['category']}] {sim['test_name']} "
              f"(similarity: {sim['similarity']:.2f})")
        print(f"     {sim['message']}...")
    print("=" * 60)


if __name__ == "__main__":
    main()

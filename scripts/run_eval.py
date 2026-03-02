#!/usr/bin/env python
"""CLI entrypoint: evaluate the RAG pipeline against a test question set.

Usage
-----
    python scripts/run_eval.py
    python scripts/run_eval.py --questions path/to/questions.json
    # or
    make eval
"""
import argparse
import json
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    stream=sys.stdout,
)

from config.settings import Settings  # noqa: E402
from src.evaluate import run_eval  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG pipeline"
    )
    parser.add_argument(
        "--questions",
        default="eval/questions.json",
        help="Path to the JSON file with test questions (default: eval/questions.json)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = Settings()
    summary = run_eval(cfg, questions_file=args.questions)

    # Print summary (omit per-question results for brevity)
    print("\nEvaluation summary:")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if k != "results"},
            indent=2,
        )
    )
    print(f"\nDetailed results saved to logs/eval_results.json")

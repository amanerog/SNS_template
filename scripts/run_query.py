#!/usr/bin/env python
"""CLI entrypoint: ask a single question against the indexed documents.

Usage
-----
    python scripts/run_query.py --query "What is the main topic?"
    python scripts/run_query.py --query "..." --json
    # or
    make ask Q="What is the main topic?"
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
from src.query import RAGPipeline  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Query the RAG document management system"
    )
    parser.add_argument(
        "--query", "-q",
        required=True,
        help="Natural-language question to ask",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit result as JSON instead of pretty text",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = Settings()
    pipeline = RAGPipeline(cfg)
    result = pipeline.ask(args.query)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print()
        print(result.pretty())

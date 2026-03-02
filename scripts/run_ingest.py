#!/usr/bin/env python
"""CLI entrypoint: build the document index.

Usage
-----
    python scripts/run_ingest.py
    # or
    make ingest
"""
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    stream=sys.stdout,
)

from config.settings import Settings  # noqa: E402
from src.ingest import run_ingest  # noqa: E402

if __name__ == "__main__":
    cfg = Settings()
    manifest = run_ingest(cfg)
    print(
        f"\nIngestion complete: "
        f"{manifest['num_docs']} doc(s)  |  "
        f"{manifest['num_chunks']} chunk(s)  |  "
        f"{manifest['ingest_time_seconds']}s"
    )

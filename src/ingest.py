"""End-to-end ingestion pipeline with MLflow experiment tracking.

Steps
-----
1. Load PDFs from ``docs_dir``.
2. Split each document into overlapping chunks.
3. Compute embeddings (local HuggingFace or OpenAI).
4. Upsert embeddings + metadata into the persistent ChromaDB index.
5. Write a manifest JSON and ingest log.
6. Log params, metrics, and artifacts to MLflow.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import mlflow

from config.settings import Settings
from src.embedder import get_embedder
from src.loader import load_pdfs
from src.splitter import split_documents
from src.vectorstore import VectorStore

logger = logging.getLogger(__name__)


def run_ingest(settings: Optional[Settings] = None) -> dict:
    """Execute the full ingestion pipeline.

    Parameters
    ----------
    settings:
        Optional pre-built :class:`~config.settings.Settings` instance.
        Loaded from environment / ``.env`` if *None*.

    Returns
    -------
    Manifest dict with ingestion summary.
    """
    cfg = settings or Settings()

    # ── Logging setup ─────────────────────────────────────────────────────────
    log_dir = Path(cfg.logs_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "ingest.log"
    _add_file_handler(log_file)

    logger.info("═══ Ingestion pipeline start ═══")
    logger.info("docs_dir=%s  index_dir=%s", cfg.docs_dir, cfg.index_dir)

    # ── MLflow experiment ─────────────────────────────────────────────────────
    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    with mlflow.start_run(run_name="ingest") as run:

        # Log all configuration as MLflow params
        mlflow.log_params(
            {
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
                "top_k": cfg.top_k,
                "embedding_provider": cfg.embedding_provider,
                "embedding_model": cfg.embedding_model,
                "llm_provider": cfg.llm_provider,
                "llm_model": cfg.llm_model,
                "collection_name": cfg.collection_name,
            }
        )

        t0 = time.time()

        # 1. Load PDFs ─────────────────────────────────────────────────────────
        documents = load_pdfs(cfg.docs_dir)
        num_docs = len(documents)
        logger.info("Loaded %d document(s)", num_docs)

        # 2. Split into chunks ─────────────────────────────────────────────────
        chunks = split_documents(documents, cfg.chunk_size, cfg.chunk_overlap)
        num_chunks = len(chunks)
        logger.info("Split into %d chunk(s)", num_chunks)

        # 3. Compute embeddings ────────────────────────────────────────────────
        embedder = get_embedder(
            cfg.embedding_provider, cfg.embedding_model, cfg.openai_api_key
        )
        texts = [c.text for c in chunks]
        logger.info("Computing embeddings for %d chunk(s) …", num_chunks)
        embeddings = embedder.embed(texts)

        # 4. Build IDs and metadata ────────────────────────────────────────────
        ids: list[str] = []
        metadatas: list[dict] = []
        for i, chunk in enumerate(chunks):
            filename = chunk.metadata.get("filename", "unknown")
            chunk_idx = chunk.metadata.get("chunk_index", i)
            chunk_id = f"{Path(filename).stem}__{chunk_idx:06d}"
            ids.append(chunk_id)
            metadatas.append(
                {
                    "doc_id": filename,
                    "chunk_id": chunk_idx,
                    "total_chunks": chunk.metadata.get("total_chunks", 0),
                    "source": chunk.metadata.get("source", ""),
                    "num_pages": chunk.metadata.get("num_pages", 0),
                }
            )

        # 5. Store in vector DB ────────────────────────────────────────────────
        store = VectorStore(cfg.index_dir, cfg.collection_name)
        store.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        logger.info("Stored %d chunk(s) in vector store", num_chunks)

        ingest_time = round(time.time() - t0, 3)

        # 6. Build manifest ────────────────────────────────────────────────────
        doc_stats: dict = {}
        for chunk, cid in zip(chunks, ids):
            fname = chunk.metadata.get("filename", "unknown")
            if fname not in doc_stats:
                doc_stats[fname] = {
                    "filename": fname,
                    "source": chunk.metadata.get("source", ""),
                    "num_pages": chunk.metadata.get("num_pages", 0),
                    "num_chunks": 0,
                    "chunk_ids": [],
                }
            doc_stats[fname]["num_chunks"] += 1
            doc_stats[fname]["chunk_ids"].append(cid)

        manifest = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "run_id": run.info.run_id,
            "index_dir": cfg.index_dir,
            "collection_name": cfg.collection_name,
            "num_docs": num_docs,
            "num_chunks": num_chunks,
            "ingest_time_seconds": ingest_time,
            "params": {
                "chunk_size": cfg.chunk_size,
                "chunk_overlap": cfg.chunk_overlap,
                "embedding_provider": cfg.embedding_provider,
                "embedding_model": cfg.embedding_model,
            },
            "docs": list(doc_stats.values()),
        }

        manifest_path = log_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2))

        # 7. Log metrics + artifacts ───────────────────────────────────────────
        mlflow.log_metrics(
            {
                "num_docs": num_docs,
                "num_chunks": num_chunks,
                "ingest_time_seconds": ingest_time,
            }
        )
        mlflow.log_artifact(str(log_file), artifact_path="logs")
        mlflow.log_artifact(str(manifest_path), artifact_path="logs")

        logger.info(
            "═══ Ingestion complete: %d docs | %d chunks | %.1fs | run_id=%s ═══",
            num_docs,
            num_chunks,
            ingest_time,
            run.info.run_id,
        )

    return manifest


# ── Helpers ───────────────────────────────────────────────────────────────────


def _add_file_handler(log_file: Path) -> None:
    """Attach a file handler to the root logger (idempotent)."""
    root = logging.getLogger()
    # Avoid duplicate handlers on repeated calls within the same process
    for h in root.handlers:
        if isinstance(h, logging.FileHandler) and h.baseFilename == str(
            log_file.resolve()
        ):
            return
    fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    fh.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(name)s — %(message)s")
    )
    root.addHandler(fh)

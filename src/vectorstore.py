"""Persistent ChromaDB vector store wrapper.

Stores embeddings + text + metadata in a local directory (``data/index/``)
that survives process restarts.  Uses cosine similarity by default.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class VectorStore:
    """Thin wrapper around a persistent ChromaDB collection.

    Parameters
    ----------
    index_dir:
        Filesystem path where ChromaDB will persist its data.
    collection_name:
        Name of the Chroma collection.  Created if it does not exist.
    """

    def __init__(self, index_dir: str, collection_name: str = "documents") -> None:
        import chromadb

        Path(index_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=index_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore ready — collection=%r  index=%s  items=%d",
            collection_name,
            index_dir,
            self._collection.count(),
        )

    # ── Write ──────────────────────────────────────────────────────────────────

    def add(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Upsert a batch of embeddings with associated text and metadata."""
        self._collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        logger.debug("Upserted %d item(s) into collection", len(ids))

    # ── Read ───────────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """Return the *top_k* most similar chunks.

        Each result dict contains:

        * ``text``     – the raw chunk text
        * ``metadata`` – the stored metadata dict
        * ``score``    – cosine similarity in [0, 1] (higher = more similar)
        """
        n = min(top_k, self._collection.count())
        if n == 0:
            logger.warning("Collection is empty — returning no results")
            return []

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        hits: List[Dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB returns cosine *distance* → convert to similarity
            hits.append(
                {"text": doc, "metadata": meta, "score": round(1.0 - dist, 6)}
            )
        return hits

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the total number of indexed chunks."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the collection (data on disk is preserved)."""
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Collection %r reset (all embeddings removed)", name)

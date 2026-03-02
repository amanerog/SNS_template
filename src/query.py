"""RAG query pipeline.

embed(query) → retrieve top-k chunks → generate answer with LLM
→ return :class:`QueryResult` with answer + structured sources.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from config.settings import Settings
from src.embedder import get_embedder
from src.llm import get_llm
from src.vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class Source:
    """A single retrieved chunk with provenance information."""

    doc: str        # filename of the source PDF
    chunk_id: int   # chunk index within that document
    score: float    # cosine similarity [0, 1]
    text: str       # raw chunk text


@dataclass
class QueryResult:
    """Complete result returned by :meth:`RAGPipeline.ask`."""

    query: str
    answer: str
    sources: List[Source] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "sources": [asdict(s) for s in self.sources],
        }

    def pretty(self) -> str:
        """Human-readable multi-line representation."""
        sep = "─" * 72
        lines = [
            sep,
            f"Query  : {self.query}",
            sep,
            f"Answer : {self.answer}",
            "",
            "Sources:",
        ]
        for i, src in enumerate(self.sources, 1):
            preview = src.text[:200].replace("\n", " ")
            lines += [
                f"  [{i}] {src.doc}  |  chunk {src.chunk_id}  |  score {src.score:.4f}",
                f"       {preview} …",
            ]
        lines.append(sep)
        return "\n".join(lines)


class RAGPipeline:
    """Stateful RAG pipeline that can be reused across multiple queries."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.cfg = settings or Settings()
        self.embedder = get_embedder(
            self.cfg.embedding_provider,
            self.cfg.embedding_model,
            self.cfg.openai_api_key,
        )
        self.store = VectorStore(self.cfg.index_dir, self.cfg.collection_name)
        self.llm = get_llm(
            self.cfg.llm_provider,
            self.cfg.llm_model,
            self.cfg.ollama_base_url,
            self.cfg.openai_api_key,
        )

    def ask(self, query: str) -> QueryResult:
        """Run the full RAG pipeline for *query*.

        Returns
        -------
        :class:`QueryResult` with ``answer`` and ``sources``.
        """
        logger.info("Query: %s", query)

        if self.store.count() == 0:
            return QueryResult(
                query=query,
                answer="The index is empty.  Run `make ingest` first.",
                sources=[],
            )

        # 1. Embed the query
        [q_emb] = self.embedder.embed([query])

        # 2. Retrieve top-k chunks
        hits = self.store.query(q_emb, top_k=self.cfg.top_k)
        if not hits:
            return QueryResult(
                query=query,
                answer="No relevant documents found.",
                sources=[],
            )

        # 3. Build prompt context (chunks separated by a divider)
        context = "\n\n---\n\n".join(h["text"] for h in hits)

        # 4. Generate answer
        answer = self.llm.generate(query, context)

        # 5. Package sources
        sources = [
            Source(
                doc=h["metadata"].get("doc_id", "unknown"),
                chunk_id=int(h["metadata"].get("chunk_id", -1)),
                score=h["score"],
                text=h["text"],
            )
            for h in hits
        ]

        logger.info("Answer generated — %d source(s) returned", len(sources))
        return QueryResult(query=query, answer=answer, sources=sources)

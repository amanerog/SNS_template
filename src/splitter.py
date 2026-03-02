"""Text chunking with configurable size and overlap.

Uses a boundary-aware character splitter that prefers to break at
paragraph → sentence → word boundaries before falling back to a hard
character cut.  No external dependencies required.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from src.loader import Document

logger = logging.getLogger(__name__)

# Ordered list of preferred break-points (tried left-to-right)
_SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split *text* into overlapping character-level chunks.

    Parameters
    ----------
    text:
        Input text to split.
    chunk_size:
        Maximum number of characters per chunk.
    chunk_overlap:
        Number of characters shared between consecutive chunks.

    Returns
    -------
    List of non-empty chunk strings.
    """
    if not text.strip():
        return []

    if len(text) <= chunk_size:
        return [text.strip()]

    chunks: List[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            tail = text[start:].strip()
            if tail:
                chunks.append(tail)
            break

        segment = text[start:end]

        # Find the best natural break point within the current window
        break_pos = -1
        for sep in _SEPARATORS:
            pos = segment.rfind(sep)
            # Only accept splits that keep the chunk reasonably long
            if pos >= chunk_size // 4:
                break_pos = pos + len(sep)
                break

        if break_pos < 0:
            break_pos = chunk_size  # hard cut

        chunk = text[start : start + break_pos].strip()
        if chunk:
            chunks.append(chunk)

        # Advance, ensuring forward progress even when overlap is large
        next_start = start + break_pos - chunk_overlap
        start = max(start + 1, next_start)

    logger.debug(
        "split_text → %d chunks (size=%d, overlap=%d)",
        len(chunks),
        chunk_size,
        chunk_overlap,
    )
    return chunks


def split_documents(
    documents: "List[Document]",
    chunk_size: int,
    chunk_overlap: int,
) -> "List[Document]":
    """Split a list of :class:`~src.loader.Document` objects into chunks.

    Each chunk inherits the parent document's metadata, augmented with
    ``chunk_index`` and ``total_chunks`` fields.
    """
    from src.loader import Document  # local import to avoid circular deps

    all_chunks: List[Document] = []
    for doc in documents:
        texts = split_text(doc.text, chunk_size, chunk_overlap)
        total = len(texts)
        for idx, text in enumerate(texts):
            meta = {**doc.metadata, "chunk_index": idx, "total_chunks": total}
            all_chunks.append(Document(text=text, metadata=meta))

    logger.info(
        "split_documents → %d chunks from %d document(s)", len(all_chunks), len(documents)
    )
    return all_chunks

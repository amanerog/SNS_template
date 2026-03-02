"""PDF document loader.

Loads every PDF found under a directory tree and returns a list of
:class:`Document` objects, one per file, with full text and metadata.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A loaded document with its raw text and source metadata."""

    text: str
    metadata: dict = field(default_factory=dict)


def load_pdfs(docs_dir: str) -> List[Document]:
    """Recursively load all PDFs from *docs_dir*.

    Returns one :class:`Document` per file.  Files that yield no
    extractable text are skipped with a warning.
    """
    docs_path = Path(docs_dir)
    if not docs_path.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    pdf_files = sorted(docs_path.glob("**/*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", docs_dir)
        return []

    documents: List[Document] = []
    for pdf_path in pdf_files:
        logger.info("Loading  %s", pdf_path.name)
        try:
            reader = PdfReader(str(pdf_path))
            pages_text: List[str] = []
            for page in reader.pages:
                pages_text.append(page.extract_text() or "")

            full_text = "\n".join(pages_text).strip()
            if not full_text:
                logger.warning("  → no text extracted (scanned PDF?): %s", pdf_path.name)
                continue

            documents.append(
                Document(
                    text=full_text,
                    metadata={
                        "source": str(pdf_path),
                        "filename": pdf_path.name,
                        "num_pages": len(reader.pages),
                    },
                )
            )
            logger.info(
                "  → %d pages  |  %d chars", len(reader.pages), len(full_text)
            )
        except Exception as exc:
            logger.error("Failed to load %s: %s", pdf_path.name, exc)

    logger.info("Loaded %d document(s) from %s", len(documents), docs_dir)
    return documents

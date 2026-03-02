"""Embedding providers: HuggingFace sentence-transformers (local) and OpenAI.

Both implement :class:`BaseEmbedder` so the rest of the pipeline is
provider-agnostic.  Switch providers via the ``EMBEDDING_PROVIDER``
environment variable.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Abstract embedding interface."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return a list of embedding vectors for *texts*."""


class HuggingFaceEmbedder(BaseEmbedder):
    """Local embeddings via sentence-transformers (no API key required)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading HuggingFace embedding model: %s", model_name)
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name

    def embed(self, texts: List[str]) -> List[List[float]]:
        show_bar = len(texts) > 10
        embeddings = self.model.encode(
            texts,
            show_progress_bar=show_bar,
            batch_size=32,
            convert_to_numpy=True,
        )
        return embeddings.tolist()


class OpenAIEmbedder(BaseEmbedder):
    """Cloud embeddings via the OpenAI API."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str = "",
    ) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key or None)
        self.model_name = model_name
        logger.info("Using OpenAI embedding model: %s", model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        response = self.client.embeddings.create(
            input=texts, model=self.model_name
        )
        return [item.embedding for item in response.data]


def get_embedder(
    provider: str,
    model: str,
    api_key: str = "",
) -> BaseEmbedder:
    """Factory that returns the correct :class:`BaseEmbedder` implementation."""
    if provider == "huggingface":
        return HuggingFaceEmbedder(model)
    if provider == "openai":
        return OpenAIEmbedder(model, api_key)
    raise ValueError(
        f"Unknown embedding provider: {provider!r}. "
        "Choose 'huggingface' or 'openai'."
    )

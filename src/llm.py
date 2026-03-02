"""LLM providers: Ollama (local), OpenAI (cloud), and a passthrough no-op.

All providers implement :class:`BaseLLM` so the RAG pipeline is
provider-agnostic.  Switch providers via the ``LLM_PROVIDER`` env var.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

_PROMPT_TEMPLATE = """\
You are a helpful assistant.  Answer the question based ONLY on the context \
provided below.  If the context does not contain enough information, answer \
with "I don't know based on the provided documents."

Context:
{context}

Question: {question}

Answer:"""


class BaseLLM(ABC):
    """Abstract LLM interface."""

    @abstractmethod
    def generate(self, question: str, context: str) -> str:
        """Return a generated answer given *question* and *context*."""


class OllamaLLM(BaseLLM):
    """Calls a locally-running Ollama instance via its HTTP API."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
    ) -> None:
        import requests as _r

        self._r = _r
        self.model = model
        self.base_url = base_url.rstrip("/")
        logger.info("LLM: Ollama  model=%s  url=%s", model, base_url)

    def generate(self, question: str, context: str) -> str:
        prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
        try:
            resp = self._r.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=120,
            )
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as exc:
            logger.error("Ollama error (%s) — returning context only", exc)
            return f"[LLM unavailable – check Ollama is running]\n\nContext:\n{context}"


class OpenAILLM(BaseLLM):
    """Calls the OpenAI chat-completions API."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str = "") -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key or None)
        self.model = model
        logger.info("LLM: OpenAI  model=%s", model)

    def generate(self, question: str, context: str) -> str:
        prompt = _PROMPT_TEMPLATE.format(context=context, question=question)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()


class NoLLM(BaseLLM):
    """Returns the retrieved context directly (no generation step)."""

    def generate(self, question: str, context: str) -> str:  # noqa: ARG002
        return f"[Context-only mode — no LLM configured]\n\n{context}"


def get_llm(
    provider: str,
    model: str,
    ollama_url: str = "http://localhost:11434",
    api_key: str = "",
) -> BaseLLM:
    """Factory that returns the correct :class:`BaseLLM` implementation."""
    if provider == "ollama":
        return OllamaLLM(model, ollama_url)
    if provider == "openai":
        return OpenAILLM(model, api_key)
    if provider == "none":
        return NoLLM()
    raise ValueError(
        f"Unknown LLM provider: {provider!r}. "
        "Choose 'ollama', 'openai', or 'none'."
    )

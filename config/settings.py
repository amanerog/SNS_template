"""Centralised configuration via environment variables / .env file."""
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Paths ─────────────────────────────────────────────────────────────────
    docs_dir: str = "data/docs"
    index_dir: str = "data/index"
    logs_dir: str = "logs"

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_provider: Literal["huggingface", "openai"] = "huggingface"
    embedding_model: str = "all-MiniLM-L6-v2"

    # ── LLM ───────────────────────────────────────────────────────────────────
    llm_provider: Literal["ollama", "openai", "none"] = "ollama"
    llm_model: str = "llama3.2"
    ollama_base_url: str = "http://localhost:11434"

    # ── Retrieval ─────────────────────────────────────────────────────────────
    top_k: int = 5

    # ── MLflow ────────────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "rag-document-management"

    # ── Vector Store ──────────────────────────────────────────────────────────
    collection_name: str = "documents"

    # ── API Keys (optional) ───────────────────────────────────────────────────
    openai_api_key: str = ""

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }

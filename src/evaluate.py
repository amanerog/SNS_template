"""Evaluation pipeline.

Runs a set of test questions through the RAG pipeline, computes
retrieval-quality metrics, and logs everything to MLflow.

Metrics
-------
mean_retrieval_score:
    Average cosine similarity of the top-k retrieved chunks across all
    test questions.  Higher is better.
mean_keyword_hit_rate:
    Fraction of expected keywords found in the concatenated retrieved
    context.  1.0 means all expected keywords were present.
eval_time_seconds:
    Wall-clock time for the full evaluation run.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlflow

from config.settings import Settings
from src.query import RAGPipeline

logger = logging.getLogger(__name__)

DEFAULT_QUESTIONS_FILE = "eval/questions.json"


# ── Helpers ───────────────────────────────────────────────────────────────────


def load_questions(path: str = DEFAULT_QUESTIONS_FILE) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        logger.warning("Questions file not found (%s) — using built-in defaults", path)
        return [
            {
                "id": "q_default_1",
                "question": "What is the main topic of the documents?",
                "expected_keywords": [],
            },
            {
                "id": "q_default_2",
                "question": "What are the key findings or conclusions?",
                "expected_keywords": [],
            },
        ]
    return json.loads(p.read_text(encoding="utf-8"))["questions"]


def _keyword_hit_rate(text: str, keywords: List[str]) -> float:
    """Fraction of *keywords* that appear (case-insensitive) in *text*."""
    if not keywords:
        return 1.0
    low = text.lower()
    hits = sum(1 for kw in keywords if kw.lower() in low)
    return hits / len(keywords)


# ── Main entry point ──────────────────────────────────────────────────────────


def run_eval(
    settings: Optional[Settings] = None,
    questions_file: str = DEFAULT_QUESTIONS_FILE,
) -> Dict[str, Any]:
    """Run evaluation and return a summary dict.

    Results are also persisted to ``logs/eval_results.json`` and logged
    as an MLflow artifact.
    """
    cfg = settings or Settings()
    questions = load_questions(questions_file)
    pipeline = RAGPipeline(cfg)

    mlflow.set_tracking_uri(cfg.mlflow_tracking_uri)
    mlflow.set_experiment(cfg.mlflow_experiment_name)

    results: List[Dict[str, Any]] = []
    retrieval_scores: List[float] = []
    hit_rates: List[float] = []

    with mlflow.start_run(run_name="eval"):
        mlflow.log_params(
            {
                "num_questions": len(questions),
                "top_k": cfg.top_k,
                "embedding_provider": cfg.embedding_provider,
                "embedding_model": cfg.embedding_model,
                "llm_provider": cfg.llm_provider,
            }
        )

        t0 = time.time()

        for q in questions:
            qid = q.get("id", "?")
            question = q["question"]
            expected_kws = q.get("expected_keywords", [])

            result = pipeline.ask(question)

            avg_score = (
                sum(s.score for s in result.sources) / len(result.sources)
                if result.sources
                else 0.0
            )
            context_text = " ".join(s.text for s in result.sources)
            hr = _keyword_hit_rate(context_text, expected_kws)

            retrieval_scores.append(avg_score)
            hit_rates.append(hr)

            row = {
                "id": qid,
                "question": question,
                "answer": result.answer,
                "avg_retrieval_score": round(avg_score, 4),
                "keyword_hit_rate": round(hr, 4),
                "num_sources": len(result.sources),
                "sources": [
                    {
                        "doc": s.doc,
                        "chunk_id": s.chunk_id,
                        "score": s.score,
                    }
                    for s in result.sources
                ],
            }
            results.append(row)
            logger.info(
                "[%s] avg_score=%.4f  hit_rate=%.2f  sources=%d",
                qid,
                avg_score,
                hr,
                len(result.sources),
            )

        elapsed = round(time.time() - t0, 3)
        mean_score = sum(retrieval_scores) / max(len(retrieval_scores), 1)
        mean_hr = sum(hit_rates) / max(len(hit_rates), 1)

        mlflow.log_metrics(
            {
                "mean_retrieval_score": round(mean_score, 4),
                "mean_keyword_hit_rate": round(mean_hr, 4),
                "eval_time_seconds": elapsed,
            }
        )

        # Persist detailed results as artifact
        out_path = Path(cfg.logs_dir) / "eval_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"results": results}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        mlflow.log_artifact(str(out_path), artifact_path="logs")

        logger.info(
            "Eval done — mean_score=%.4f  mean_hit_rate=%.4f  %.1fs",
            mean_score,
            mean_hr,
            elapsed,
        )

    return {
        "mean_retrieval_score": round(mean_score, 4),
        "mean_keyword_hit_rate": round(mean_hr, 4),
        "eval_time_seconds": elapsed,
        "results": results,
    }

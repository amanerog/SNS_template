# RAG Document Management System — POC

End-to-end, **provider-agnostic**, locally reproducible Retrieval-Augmented Generation (RAG) system.
Drop PDFs in, build the index, ask questions, evaluate, ship.

---

## Architecture

```
data/docs/  (PDFs)
    │
    ▼  pypdf  ──────────────────────────────────────────
  Documents (text + metadata)
    │
    ▼  boundary-aware character splitter
  Chunks  (chunk_size chars, chunk_overlap overlap)
    │
    ▼  sentence-transformers  OR  OpenAI Embeddings
  Embeddings
    │
    ▼  ChromaDB  (PersistentClient)
  data/index/  ◄──── persists across restarts
    │
    ▼  cosine similarity search (top_k)
  Retrieved chunks  ──►  LLM (Ollama / OpenAI / none)  ──►  Answer + Sources
                                    │
                             MLflow Tracking
                    (params · metrics · artifacts)
```

---

## Quick Start (local, no Docker)

### 1 — Install dependencies

```bash
make setup
```

### 2 — Configure

```bash
cp .env.example .env
# Edit .env: choose providers, models, chunking params, etc.
```

### 3 — Add PDFs

```bash
cp /your/documents/*.pdf data/docs/
```

### 4 — Start MLflow

```bash
make mlflow-local-up
# UI at http://localhost:5000
```

### 5 — Build index

```bash
make ingest
```

### 6 — Ask a question

```bash
make ask Q="What is the main topic of the documents?"
```

### 7 — Evaluate

```bash
make eval
# Edit eval/questions.json to add domain-specific questions
```

---

## Embedding Providers

| `EMBEDDING_PROVIDER` | `EMBEDDING_MODEL` | Requires |
|---|---|---|
| `huggingface` *(default)* | `all-MiniLM-L6-v2` | nothing — runs fully locally |
| `openai` | `text-embedding-3-small` | `OPENAI_API_KEY` |

---

## LLM Providers

| `LLM_PROVIDER` | `LLM_MODEL` | Requires |
|---|---|---|
| `ollama` *(default)* | `llama3.2` | [Ollama](https://ollama.com) running locally |
| `openai` | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `none` | — | nothing — returns retrieved context as-is |

### Start Ollama (if using it)

```bash
ollama serve &
ollama pull llama3.2
```

---

## MLflow Tracking

Every `make ingest` and `make eval` run opens a new MLflow run under the
experiment `rag-document-management`.

### `ingest` run

| Type | Key | Value |
|---|---|---|
| Param | `chunk_size` | e.g. `512` |
| Param | `chunk_overlap` | e.g. `64` |
| Param | `top_k` | e.g. `5` |
| Param | `embedding_provider` | `huggingface` |
| Param | `embedding_model` | `all-MiniLM-L6-v2` |
| Param | `llm_provider` | `ollama` |
| Metric | `num_docs` | number of PDFs ingested |
| Metric | `num_chunks` | total chunks stored |
| Metric | `ingest_time_seconds` | wall-clock time |
| Artifact | `logs/ingest.log` | full ingest log |
| Artifact | `logs/manifest.json` | per-document stats |

### `eval` run

| Type | Key |
|---|---|
| Metric | `mean_retrieval_score` |
| Metric | `mean_keyword_hit_rate` |
| Metric | `eval_time_seconds` |
| Artifact | `logs/eval_results.json` |

---

## Query Response Format

```json
{
  "query": "What is the main topic?",
  "answer": "The documents describe …",
  "sources": [
    {
      "doc": "report_2024.pdf",
      "chunk_id": 12,
      "score": 0.8741,
      "text": "…chunk text…"
    }
  ]
}
```

---

## Docker

```bash
make docker-build        # builds rag-trainer:latest + rag-mlflow:latest
make docker-push REGISTRY=myregistry.io/myorg   # push
```

### Run trainer in Docker

```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/logs:/app/logs \
  --env-file .env \
  rag-trainer:latest
```

Override command for querying:

```bash
docker run --rm \
  -v $(pwd)/data:/app/data \
  --env-file .env \
  rag-trainer:latest \
  python scripts/run_query.py --query "What is the main topic?"
```

---

## Kubernetes / Minikube

### Prerequisites

```bash
minikube start
```

### Deploy MLflow

```bash
make k8s-up
```

This:
1. Builds `rag-mlflow:latest` **inside** Minikube's Docker daemon (no registry needed)
2. Applies `k8s/mlflow-pvc.yaml` → 5 Gi PVC backed by Minikube's filesystem
3. Applies `k8s/mlflow-deployment.yaml` → single-replica Deployment (Recreate strategy for SQLite)
4. Applies `k8s/mlflow-service.yaml` → NodePort 30500

```bash
minikube service mlflow-service --url   # get the URL
```

### Status / teardown

```bash
make k8s-status
make k8s-down        # removes Deployment/Service; PVC is kept by default
```

---

## Configuration Reference

All settings can be overridden via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `DOCS_DIR` | `data/docs` | PDF input directory |
| `INDEX_DIR` | `data/index` | ChromaDB persistence directory |
| `LOGS_DIR` | `logs` | Log + artifact output directory |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between consecutive chunks |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` or `openai` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model name |
| `LLM_PROVIDER` | `ollama` | `ollama`, `openai`, or `none` |
| `LLM_MODEL` | `llama3.2` | LLM model name |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `TOP_K` | `5` | Retrieved chunks per query |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow tracking server URI |
| `MLFLOW_EXPERIMENT_NAME` | `rag-document-management` | MLflow experiment |
| `COLLECTION_NAME` | `documents` | ChromaDB collection name |
| `OPENAI_API_KEY` | _(empty)_ | Required for OpenAI providers |

---

## Project Structure

```
.
├── config/
│   └── settings.py           # Pydantic-settings configuration
├── src/
│   ├── loader.py             # PDF → Document (pypdf)
│   ├── splitter.py           # Document → Chunks (boundary-aware)
│   ├── embedder.py           # Chunks → Embeddings (HuggingFace / OpenAI)
│   ├── vectorstore.py        # ChromaDB persistent wrapper
│   ├── llm.py                # LLM abstraction (Ollama / OpenAI / none)
│   ├── ingest.py             # Ingest pipeline + MLflow tracking
│   ├── query.py              # RAG query pipeline → QueryResult
│   └── evaluate.py           # Evaluation pipeline + MLflow tracking
├── scripts/
│   ├── run_ingest.py         # CLI: make ingest
│   ├── run_query.py          # CLI: make ask Q="..."
│   └── run_eval.py           # CLI: make eval
├── eval/
│   └── questions.json        # Test questions (edit with your domain Q&A)
├── docker/
│   └── Dockerfile.trainer    # Multi-stage image for ingest/query
├── mlflow/
│   └── Dockerfile.mlflow     # MLflow tracking server image
├── k8s/
│   ├── mlflow-pvc.yaml       # 5 Gi PVC (Minikube standard storage class)
│   ├── mlflow-deployment.yaml
│   └── mlflow-service.yaml   # NodePort 30500
├── data/
│   ├── docs/                 # ← put your PDFs here
│   └── index/                # ← ChromaDB writes here (auto-created)
├── logs/                     # ← ingest.log, manifest.json, eval_results.json
├── .env.example
├── Makefile
└── requirements.txt
```

---

## Extending

* **Add a new embedding provider** → implement `BaseEmbedder` in `src/embedder.py` and add a branch in `get_embedder()`.
* **Add a new LLM** → implement `BaseLLM` in `src/llm.py` and add a branch in `get_llm()`.
* **Swap the vector store** → implement the same `add / query / count / reset` interface in `src/vectorstore.py`.
* **Custom eval metrics** → edit `src/evaluate.py`; all metrics are forwarded to MLflow automatically.

## ── RAG Document Management System ──────────────────────────────────────────
## Makefile — local → MLflow → ingest → ask → eval → docker → k8s
## ─────────────────────────────────────────────────────────────────────────────

SHELL       := /bin/bash
PYTHON      ?= python
PIP         ?= pip

# ── Tunables ──────────────────────────────────────────────────────────────────
MLFLOW_PORT      ?= 5000
MLFLOW_DB        ?= sqlite:///mlruns/mlflow.db
MLFLOW_ARTIFACTS ?= ./mlruns/artifacts
IMAGE_TAG        ?= latest
REGISTRY         ?=                       ## docker registry prefix (optional)
Q                ?= What is this document about?

.PHONY: all help setup \
        mlflow-local-up mlflow-local-down \
        ingest ask eval \
        docker-build docker-push \
        k8s-up k8s-down k8s-status \
        clean reset

# ─────────────────────────────────────────────────────────────────────────────
all: help

help:
	@printf '\n'
	@printf '  \033[1mRAG Document Management System\033[0m\n'
	@printf '  ────────────────────────────────────────────────────────────────\n'
	@printf '  %-22s %s\n' 'setup'            'Install Python dependencies'
	@printf '  %-22s %s\n' 'mlflow-local-up'  'Start MLflow tracking server (background)'
	@printf '  %-22s %s\n' 'mlflow-local-down' 'Stop local MLflow server'
	@printf '  %-22s %s\n' 'ingest'           'Load PDFs → chunk → embed → index  [+ MLflow]'
	@printf '  %-22s %s\n' 'ask Q="..."'      'Ask a question and print answer + sources'
	@printf '  %-22s %s\n' 'eval'             'Run test question suite  [+ MLflow]'
	@printf '  %-22s %s\n' 'docker-build'     'Build rag-trainer and rag-mlflow images'
	@printf '  %-22s %s\n' 'docker-push'      'Push images to REGISTRY (set REGISTRY=...)'
	@printf '  %-22s %s\n' 'k8s-up'           'Build Minikube image + apply k8s/ manifests'
	@printf '  %-22s %s\n' 'k8s-down'         'Delete Kubernetes resources'
	@printf '  %-22s %s\n' 'k8s-status'       'Show pod / service / PVC status'
	@printf '  %-22s %s\n' 'clean'            'Remove generated index, logs, mlruns'
	@printf '  %-22s %s\n' 'reset'            'clean + remove __pycache__'
	@printf '\n'


# ── Setup ─────────────────────────────────────────────────────────────────────
setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	mkdir -p data/docs data/index logs mlruns/artifacts
	@echo "Setup complete.  Copy .env.example → .env and add PDFs to data/docs/"


# ── MLflow local server ───────────────────────────────────────────────────────
mlflow-local-up: ## Start MLflow in the background and write its PID
	@mkdir -p mlruns/artifacts logs
	@echo "Starting MLflow on port $(MLFLOW_PORT) …"
	@mlflow server \
		--backend-store-uri $(MLFLOW_DB) \
		--default-artifact-root $(MLFLOW_ARTIFACTS) \
		--host 0.0.0.0 \
		--port $(MLFLOW_PORT) \
		--workers 2 \
		> logs/mlflow.log 2>&1 & \
	echo $$! > .mlflow.pid
	@sleep 2
	@echo "MLflow UI → http://localhost:$(MLFLOW_PORT)"
	@echo "PID       → $$(cat .mlflow.pid)"

mlflow-local-down: ## Stop the background MLflow server
	@if [ -f .mlflow.pid ]; then \
		PID=$$(cat .mlflow.pid); \
		kill $$PID 2>/dev/null && echo "MLflow (PID $$PID) stopped." || true; \
		rm -f .mlflow.pid; \
	else \
		pkill -f "mlflow server" 2>/dev/null && echo "MLflow stopped." || echo "MLflow was not running."; \
	fi


# ── Pipeline ──────────────────────────────────────────────────────────────────
ingest: ## Build document index; logs params/metrics/artifacts to MLflow
	@echo "═══ Building document index ═══"
	$(PYTHON) scripts/run_ingest.py

ask: ## Ask a question (make ask Q="your question")
	@echo "═══ Query: $(Q) ═══"
	$(PYTHON) scripts/run_query.py --query "$(Q)"

eval: ## Run evaluation suite; logs metrics to MLflow
	@echo "═══ Running evaluation ═══"
	$(PYTHON) scripts/run_eval.py


# ── Docker ────────────────────────────────────────────────────────────────────
_img_prefix = $(if $(REGISTRY),$(REGISTRY)/,)

docker-build: ## Build both Docker images
	docker build \
		-f docker/Dockerfile.trainer \
		-t $(_img_prefix)rag-trainer:$(IMAGE_TAG) \
		.
	docker build \
		-f mlflow/Dockerfile.mlflow \
		-t $(_img_prefix)rag-mlflow:$(IMAGE_TAG) \
		.
	@echo "Built: $(_img_prefix)rag-trainer:$(IMAGE_TAG)  $(_img_prefix)rag-mlflow:$(IMAGE_TAG)"

docker-push: ## Push images to REGISTRY (requires REGISTRY=<host/org>)
	@[ -n "$(REGISTRY)" ] || (echo "Set REGISTRY=<host/org> first" && exit 1)
	docker push $(REGISTRY)/rag-trainer:$(IMAGE_TAG)
	docker push $(REGISTRY)/rag-mlflow:$(IMAGE_TAG)


# ── Kubernetes / Minikube ─────────────────────────────────────────────────────
k8s-up: ## Build image inside Minikube, apply manifests, wait for rollout
	@echo "Loading rag-mlflow image into Minikube's Docker daemon …"
	eval $$(minikube docker-env) && \
		docker build -f mlflow/Dockerfile.mlflow -t rag-mlflow:$(IMAGE_TAG) .
	kubectl apply -f k8s/
	@echo "Waiting for rollout …"
	kubectl rollout status deployment/mlflow --timeout=120s
	@echo ""
	@echo "MLflow URL: $$(minikube service mlflow-service --url 2>/dev/null || echo 'run: minikube service mlflow-service --url')"

k8s-down: ## Remove all k8s/ resources (PVC data is preserved)
	kubectl delete -f k8s/ --ignore-not-found

k8s-status: ## Show pod, service, and PVC status for the mlflow stack
	kubectl get pods,svc,pvc -l app=mlflow


# ── Cleanup ───────────────────────────────────────────────────────────────────
clean: ## Remove generated artefacts (index, logs, mlruns)
	rm -rf data/index/* logs/*.log logs/manifest.json logs/eval_results.json
	rm -rf mlruns/ .mlflow.pid

reset: clean ## Full reset including Python bytecode cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	@echo "Repository fully reset."

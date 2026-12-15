.RECIPEPREFIX := >
PY ?= python
COMPOSE ?= docker compose

export PYTHONPATH := src
export VERIMED_STORE ?= auto

ifeq ($(OS),Windows_NT)
export SSL_CERT_FILE := $(CURDIR)/data/windows-roots.pem
export REQUESTS_CA_BUNDLE := $(CURDIR)/data/windows-roots.pem
endif

.PHONY: help up down logs ingest rebuild eval ui ui-streamlit test clean

help:
> @echo "VeriMed targets:"
> @echo "  make up       start HydraDB 0.5.0 with docker compose"
> @echo "  make ingest   build graph + vector index if stale"
> @echo "  make rebuild  rebuild graph + vector index from scratch"
> @echo "  make eval     rerun every benchmark number from scratch (EVAL_LIMIT=n for a subset)"
> @echo "  make ui       launch the proof workspace at http://127.0.0.1:8501"
> @echo "  make test     run the unit and agent integration tests"

up:
> @mkdir -p .hydradb/store
> @test -s .hydradb/auth-token || printf '%s\n' 'local-development-token-32-bytes' > .hydradb/auth-token
> $(COMPOSE) up -d hydradb
> @echo "waiting for HydraDB on 127.0.0.1:9090 ..."
> @for i in $$(seq 1 60); do curl -fsS http://127.0.0.1:9090/readyz >/dev/null 2>&1 && { echo "HydraDB ready"; exit 0; }; sleep 2; done; $(COMPOSE) logs --tail 60 hydradb; exit 1

down:
> $(COMPOSE) down

logs:
> $(COMPOSE) logs -f --tail 100 hydradb

ingest:
> $(PY) -m verimed.ingest --if-needed

rebuild:
> $(PY) -m verimed.ingest --rebuild

eval:
> $(PY) -m verimed.evaluate --fresh $(if $(EVAL_LIMIT),--limit $(EVAL_LIMIT),)

ui:
> @powershell -ExecutionPolicy Bypass -File run_ui.ps1

ui-streamlit:
> $(PY) -m streamlit run app.py

test:
> $(PY) -m unittest discover -s tests -v

clean:
> @echo "Removing generated graph, vector index and eval artifacts."
> @$(PY) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True) for p in [pathlib.Path('artifacts/graph'), pathlib.Path('artifacts/index'), pathlib.Path('artifacts/eval_results.json'), pathlib.Path('artifacts/eval_report.md'), pathlib.Path('artifacts/eval_pipeline.json'), pathlib.Path('artifacts/ingest_manifest.json')]]"

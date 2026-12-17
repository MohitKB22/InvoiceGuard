.PHONY: install dev test test-pg eval eval-llm golden golden-check bench up down lint

install:
	pip install -e ".[dev,eval,ml,guardrails]" && python -m spacy download en_core_web_sm

dev:            ## API on :8000, everything in memory
	uvicorn app.main:app --reload

erp:            ## mock ERP on :8100
	uvicorn erp_mock.main:app --port 8100

test:
	pytest tests -q

test-pg:        ## needs Postgres + pgvector, e.g. `make up` first
	TEST_DATABASE_URL=postgresql://invoiceguard:invoiceguard@localhost:5432/invoiceguard pytest tests -q

eval:           ## offline eval + gate (what CI runs)
	python -m evals.run_eval --profile offline --gate && pytest evals -q -m "not llm"

eval-llm:       ## real models; costs money
	RUN_LLM_EVALS=1 python -m evals.run_eval --profile llm --gate && RUN_LLM_EVALS=1 pytest evals -q -m llm

golden:
	python -m data.synthetic.generate --out data/golden --seed 2026

golden-check:
	python -m data.synthetic.generate --out data/golden --seed 2026 --check

bench:
	python -m bench.run_bench --target rules --n 66

up:
	docker compose -f infra/docker-compose.yml up --build

down:
	docker compose -f infra/docker-compose.yml down

lint:
	ruff check app erp_mock evals bench tests data/synthetic

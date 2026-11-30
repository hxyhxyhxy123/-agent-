.PHONY: install dev run mcp mcp-check eval eval-llm eval-e2e docker-up docker-down clean

install:
	pip install -e .

dev:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 9900 --reload

run:
	python -m uvicorn app.main:app --host 0.0.0.0 --port 9900

mcp:
	python -m app.mcp.server

mcp-check:
	python scripts/check_mcp_server.py

eval:
	python scripts/evaluate_metrics.py

eval-llm:
	python scripts/evaluate_metrics.py --router-mode llm --with-agent-e2e

eval-e2e:
	python scripts/evaluate_metrics.py --router-mode llm --with-agent-e2e --with-e2e --api-base http://127.0.0.1:9900

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	rm -rf data/db __pycache__ */__pycache__ */*/__pycache__ .pytest_cache

.PHONY: install run mock test lint eval bench up
install: ; python -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt
mock: ; uvicorn gateway.mock_upstream:app --port 9001
run: ; CONFIG_PATH=config/gateway.local.yaml BOOTSTRAP_KEY=gw_local uvicorn gateway.app:app_factory --factory --port 8080 --reload
test: ; pytest -q
lint: ; ruff check .
eval: ; python -m eval.gate
bench: ; bash bench/run_bench.sh
up: ; docker compose up --build

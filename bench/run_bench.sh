#!/usr/bin/env bash
# Benchmarks: direct upstream vs our gateway (cache miss / cache hit) vs LiteLLM proxy, same mock upstream, same load.
# Usage: bash bench/run_bench.sh   (needs: .venv with the gateway deps, .venv-bench with locust + litellm[proxy])
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
USERS="${USERS:-20}"; DURATION="${DURATION:-15s}"; OUT="${OUT:-bench/out}"; mkdir -p "$OUT"
GW_PY="${GW_PY:-$ROOT/.venv/bin}"; BENCH_PY="${BENCH_PY:-${ROOT}/../.venv-bench/bin}"
rm -f /tmp/bench_gw.db
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }; trap cleanup EXIT

MOCK_TTFT_MS=50 MOCK_TOKEN_MS=0 MOCK_N_TOKENS=32 "$GW_PY/uvicorn" gateway.mock_upstream:app --port 9001 --log-level error & PIDS+=($!)
CONFIG_PATH=config/gateway.local.yaml DATABASE_URL=sqlite+aiosqlite:////tmp/bench_gw.db BOOTSTRAP_KEY=gw_bench LOG_LEVEL=WARNING \
  "$GW_PY/uvicorn" gateway.app:app_factory --factory --port 8080 --log-level error & PIDS+=($!)
"$BENCH_PY/litellm" --config bench/litellm_config.yaml --port 4000 --num_workers 1 > "$OUT/litellm.log" 2>&1 & PIDS+=($!)
for i in $(seq 1 120); do curl -sf localhost:4000/health/liveliness >/dev/null 2>&1 && curl -sf localhost:8080/healthz >/dev/null && break; sleep 1; done

run() { # name host path model key unique bypass
  echo ">> $1"; BENCH_PATH=$3 BENCH_MODEL=$4 BENCH_KEY=$5 BENCH_UNIQUE=$6 BENCH_BYPASS=$7 \
  "$BENCH_PY/locust" -f bench/locustfile.py --headless -u "$USERS" -r "$USERS" -t "$DURATION" --host "$2" --csv "$OUT/$1" --only-summary >/dev/null 2>&1
}
# warm each target so imports/connection pools are hot
for h in "http://127.0.0.1:9001 /v1/chat/completions mock x" "http://127.0.0.1:8080 /v1/chat/completions fast gw_bench" "http://127.0.0.1:4000 /v1/chat/completions fast sk-bench-1234"; do
  set -- $h; for _ in 1 2 3; do curl -s -o /dev/null "$1$2" -H "Authorization: Bearer $4" -H "Content-Type: application/json" -d "{\"model\":\"$3\",\"messages\":[{\"role\":\"user\",\"content\":\"warm\"}]}"; done; done
run direct          http://127.0.0.1:9001 /v1/chat/completions mock ""        1 0
run gateway_miss    http://127.0.0.1:8080 /v1/chat/completions fast gw_bench  1 1
run litellm         http://127.0.0.1:4000 /v1/chat/completions fast sk-bench-1234 1 0
run gateway_hit     http://127.0.0.1:8080 /v1/chat/completions fast gw_bench  0 0
"$BENCH_PY/python" bench/summarize.py "direct (upstream only, 50ms)=$OUT/direct" "our gateway - cache miss=$OUT/gateway_miss" "LiteLLM proxy=$OUT/litellm" "our gateway - cache hit=$OUT/gateway_hit" | tee "$OUT/results.md"

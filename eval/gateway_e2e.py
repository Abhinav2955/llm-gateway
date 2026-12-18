"""In-process end-to-end scenarios against the mock upstream (deterministic, no network, runs in CI).
Measures gateway overhead, cache effectiveness, failover, hedging, cascade and singleflight."""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
from pathlib import Path

import httpx

from gateway.app import create_app
from gateway.config import GatewayConfig, Settings
from gateway.mock_upstream import create_mock_app


def pct(vals: list[float], q: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, int(q * len(s)))]


def cfg(ttft_slow: int = 1500) -> GatewayConfig:
    return GatewayConfig.model_validate({
        "providers": [{"name": "mock", "base_url": "http://mock/v1"}, {"name": "mock2", "base_url": "http://mock/v1"}],
        "routes": [
            {"name": "fast", "targets": [{"provider": "mock", "model": "mock", "price_in": 0.5, "price_out": 1.5}]},
            {"name": "resilient", "targets": [{"provider": "mock", "model": "mock-flaky-40", "price_in": 0.5, "price_out": 1.5},
                                              {"provider": "mock2", "model": "mock", "price_in": 0.5, "price_out": 1.5}]},
            {"name": "hedged", "strategy": "hedge", "hedge_after_ms": 150, "adaptive_hedge": False,
             "targets": [{"provider": "mock", "model": f"mock-slow-{ttft_slow}"}, {"provider": "mock2", "model": "mock"}]},
            {"name": "cascade", "strategy": "cascade",
             "targets": [{"provider": "mock", "model": "mock-unsure", "price_in": 0.05, "price_out": 0.08},
                         {"provider": "mock2", "model": "mock", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "adaptive", "strategy": "adaptive",
             "targets": [{"provider": "mock", "model": "mock-small", "price_in": 0.05, "price_out": 0.08},
                         {"provider": "mock2", "model": "mock-large", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "verified_bad", "strategy": "cascade", "verify": "agree",
             "targets": [{"provider": "mock", "model": "mock-variable", "price_in": 0.05, "price_out": 0.08},
                         {"provider": "mock2", "model": "mock-large", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "verified_good", "strategy": "cascade", "verify": "agree",
             "targets": [{"provider": "mock", "model": "mock-small", "price_in": 0.05, "price_out": 0.08},
                         {"provider": "mock2", "model": "mock-large", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "plain_good", "strategy": "cascade",
             "targets": [{"provider": "mock", "model": "mock-small", "price_in": 0.05, "price_out": 0.08},
                         {"provider": "mock2", "model": "mock-large", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "large_only", "targets": [{"provider": "mock2", "model": "mock-large", "price_in": 0.59, "price_out": 0.79}]},
            {"name": "slow", "targets": [{"provider": "mock", "model": "mock-slow-300"}]},
        ],
        "cache": {"semantic_threshold": 0.88},
        "limits": {"default_rpm": 10**9, "default_daily_tokens": 10**12, "default_daily_usd": 10**9},
        "resilience": {"retry_backoff_ms": 1, "breaker_failures": 10**6},  # keep breaker out of this measurement
    })


async def run(n_overhead: int = 300) -> dict:
    mock = create_mock_app(ttft_ms=0, token_ms=0, n_tokens=16)
    clients = {n: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/") for n in ("mock", "mock2")}
    tmp = tempfile.mkdtemp()
    settings = Settings(database_url=f"sqlite+aiosqlite:///{tmp}/e.db", bootstrap_key="k", usage_flush_interval_s=3600, config_path="x")
    app = create_app(settings, cfg(), clients)
    H = {"Authorization": "Bearer k"}
    out: dict = {}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            async def chat(route, content, **kw):
                return await c.post("/v1/chat/completions", headers=H, json={"model": route, "messages": [{"role": "user", "content": content}], **kw})

            # ---- 1. gateway overhead (zero-latency upstream => everything measured is gateway work)
            direct = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/")
            for i in range(30):  # warmup
                await direct.post("chat/completions", json={"model": "mock", "messages": [{"role": "user", "content": f"w{i}"}]})
                await chat("fast", f"warm {i}")
            d_lat, g_lat, h_lat = [], [], []
            for i in range(n_overhead):
                t = time.perf_counter()
                await direct.post("chat/completions", json={"model": "mock", "messages": [{"role": "user", "content": f"direct {i}"}]})
                d_lat.append((time.perf_counter() - t) * 1000)
                t = time.perf_counter()
                r = await chat("fast", f"unique prompt {i}")
                g_lat.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200 and r.headers["x-gateway-cache"] == "miss"
            for i in range(n_overhead):
                t = time.perf_counter()
                r = await chat("fast", f"unique prompt {i % 50}")
                h_lat.append((time.perf_counter() - t) * 1000)
            out["overhead"] = {
                "direct_p50_ms": round(pct(d_lat, .5), 3), "direct_p95_ms": round(pct(d_lat, .95), 3),
                "gateway_miss_p50_ms": round(pct(g_lat, .5), 3), "gateway_miss_p95_ms": round(pct(g_lat, .95), 3),
                "overhead_p50_ms": round(pct(g_lat, .5) - pct(d_lat, .5), 3), "overhead_p95_ms": round(pct(g_lat, .95) - pct(d_lat, .95), 3),
                "gateway_hit_p50_ms": round(pct(h_lat, .5), 3), "gateway_hit_p95_ms": round(pct(h_lat, .95), 3)}

            # ---- 2. cache effectiveness on a skewed workload (30 questions, 5 casing/punctuation variants each, repeated)
            slow_mock = create_mock_app(ttft_ms=40, token_ms=0, n_tokens=16)  # noqa: F841 (documented latency model)
            qs = [f"Explain topic number {i} in detail" for i in range(30)]
            variants = lambda q, k: [q, q.lower(), q + "?", q.upper().replace("TOPIC NUMBER", "topic number"), "  " + q][k % 5]  # noqa: E731
            hits = total = 0
            for rep in range(6):
                for i, q in enumerate(qs):
                    r = await chat("fast", variants(q, rep + i), temperature=0)
                    total += 1
                    hits += r.headers["x-gateway-cache"] != "miss"
            snap = app.state.gw.stats.snapshot()
            out["cache"] = {"requests": total, "hit_rate": round(hits / total, 4),
                            "cost_avoided_pct": round(100 * snap["cost_avoided_usd"] / max(1e-12, snap["cost_usd"] + snap["cost_avoided_usd"]), 1)}

            # ---- 3. resilience: 40%-flaky primary
            ok = 0
            lat = []
            N = 300
            for i in range(N):
                t = time.perf_counter()
                r = await chat("resilient", f"flaky {i}")
                lat.append((time.perf_counter() - t) * 1000)
                ok += r.status_code == 200
            direct_ok = 0
            for i in range(N):
                rr = await direct.post("chat/completions", json={"model": "mock-flaky-40", "messages": [{"role": "user", "content": str(i)}]})
                direct_ok += rr.status_code == 200
            out["resilience"] = {"requests": N, "gateway_success_rate": round(ok / N, 4), "direct_success_rate": round(direct_ok / N, 4),
                                 "p95_ms": round(pct(lat, .95), 2)}

            # ---- 4. hedging against a 1.5 s tail
            hl = []
            for i in range(30):
                t = time.perf_counter()
                r = await chat("hedged", f"hedge {i}")
                hl.append((time.perf_counter() - t) * 1000)
                assert r.status_code == 200
            out["hedge"] = {"primary_latency_ms": 1500, "hedge_after_ms": 150, "p50_ms": round(pct(hl, .5), 1), "p95_ms": round(pct(hl, .95), 1)}

            # ---- 5. cascade
            valid = 0
            for i in range(30):
                r = await chat("cascade", f"cascade {i}")
                valid += r.status_code == 200 and "not sure" not in r.json()["choices"][0]["message"]["content"]
            out["cascade"] = {"requests": 30, "valid_answer_rate": round(valid / 30, 4)}

            # ---- 6. singleflight
            before = mock.state.calls.get("mock-slow-300", 0)
            rs = await asyncio.gather(*[chat("slow", "thundering herd") for _ in range(50)])
            out["singleflight"] = {"concurrent": 50, "upstream_calls": mock.state.calls["mock-slow-300"] - before,
                                   "all_ok": all(r.status_code == 200 for r in rs)}
            # ---- 7. adaptive routing: small tasks -> small model, complex tasks -> large model, vs always-large
            simple = [f"What is the capital of country number {i}?" for i in range(20)] + [f"Translate the word apple{i} to French" for i in range(10)]
            hard = [f"Please analyze the trade-offs of design option {i} step by step" for i in range(10)] + [f"Implement an algorithm for task {i}" for i in range(5)]
            bypass = {**H, "x-gateway-cache": "bypass"}

            async def run_route(route, prompts):
                c0 = app.state.gw.stats.cost  # exact accounted cost (response headers are rounded)
                rs = [await c.post("/v1/chat/completions", headers=bypass, json={"model": route, "messages": [{"role": "user", "content": q}]}) for q in prompts]
                return rs, app.state.gw.stats.cost - c0

            rs_s, cost_s = await run_route("adaptive", simple)
            rs_h, cost_h = await run_route("adaptive", hard)
            _, cost_large = await run_route("large_only", simple + hard)
            out["adaptive"] = {
                "simple_to_small_rate": round(sum(r.headers["x-gateway-model"] == "mock-small" for r in rs_s) / len(rs_s), 4),
                "complex_to_large_rate": round(sum(r.headers["x-gateway-model"] == "mock-large" for r in rs_h) / len(rs_h), 4),
                "cost_vs_always_large": round((cost_s + cost_h) / cost_large, 4)}
            # ---- 8. verifier: inconsistent small model must be escalated, consistent one kept; verification is billed
            qs = [f"verification question {i}" for i in range(30)]
            rs_bad, _ = await run_route("verified_bad", qs)
            rs_good, cost_good = await run_route("verified_good", qs)
            _, cost_plain = await run_route("plain_good", qs)
            out["verifier"] = {
                "inconsistent_model_escalated_rate": round(sum(r.headers["x-gateway-model"] == "mock-large" for r in rs_bad) / len(qs), 4),
                "consistent_model_escalated_rate": round(sum(r.headers["x-gateway-model"] == "mock-large" for r in rs_good) / len(qs), 4),
                "verification_cost_multiplier": round(cost_good / cost_plain, 3)}
            await direct.aclose()
    return out


if __name__ == "__main__":
    res = asyncio.run(run())
    print(json.dumps(res, indent=2))
    Path(__file__).with_name("results").mkdir(exist_ok=True)
    Path(__file__).with_name("results").joinpath("e2e.json").write_text(json.dumps(res, indent=2))

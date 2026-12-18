import pytest


async def test_fallback_pool_used_only_when_all_primaries_fail(env):
    r = await env.chat("pool one", model="pooled_fallback")
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock2" and int(r.headers["x-gateway-fallbacks"]) >= 1


async def test_cascade_and_adaptive_routes_fall_back_to_pool(env):
    for route in ("pooled_cascade", "pooled_adaptive"):
        r = await env.chat(f"pool {route}", model=route)
        assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock2", route
    m = (await env.client.get("/metrics")).text
    assert 'gateway_cascade_escalations_total{reason="fallback_pool",route="pooled_cascade"} 1.0' in m


async def test_streaming_falls_back_to_pool(env):
    body = {"model": "pooled_fallback", "stream": True, "messages": [{"role": "user", "content": "pool stream"}]}
    r = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock2" and r.text.rstrip().endswith("[DONE]")


async def test_healthy_primary_never_touches_the_pool(env):
    r = await env.chat("healthy", model="pooled_healthy")
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock"
    assert "mock-large" not in env.mock.state.calls          # the pool model was never called


async def test_pool_does_not_mask_client_errors(env):
    r = await env.chat("bad request", model="badreq")
    assert r.status_code == 400


async def test_pool_billing_uses_the_pool_target_price(env):
    r = await env.chat("billing", model="pooled_fallback")
    u = r.json()["usage"]
    expected = (u["prompt_tokens"] * 1 + u["completion_tokens"] * 2) / 1e6   # price of the pool target, not of the failed primary
    assert float(r.headers["x-gateway-cost-usd"]) == pytest.approx(expected, abs=1e-8)

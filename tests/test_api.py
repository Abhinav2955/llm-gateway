import asyncio
import json
import time


async def test_auth_and_unknown_model(env):
    r = await env.client.post("/v1/chat/completions", json={"model": "fast", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401 and r.json()["error"]["code"] == "missing_api_key"
    r = await env.client.post("/v1/chat/completions", headers={"Authorization": "Bearer nope"}, json={"model": "fast", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 401 and r.json()["error"]["code"] == "invalid_api_key"
    r = await env.chat(model="does-not-exist")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
    r = await env.client.post("/v1/chat/completions", headers=env.h, json={"model": "fast", "messages": []})
    assert r.status_code == 400


async def test_basic_completion_and_headers(env):
    r = await env.chat("hello world")
    assert r.status_code == 200
    assert r.headers["x-gateway-cache"] == "miss" and r.headers["x-gateway-provider"] == "mock"
    assert r.json()["choices"][0]["message"]["content"].startswith("Mock answer")
    assert float(r.headers["x-gateway-cost-usd"]) > 0


async def test_exact_cache_hit_saves_upstream_call(env):
    a = await env.chat("same question please")
    b = await env.chat("same question please")
    assert a.headers["x-gateway-cache"] == "miss" and b.headers["x-gateway-cache"] == "exact"
    assert env.mock.state.calls["mock"] == 1
    assert a.json()["choices"] == b.json()["choices"] and a.json()["id"] != b.json()["id"]
    assert float(b.headers["x-gateway-latency-ms"]) < float(a.headers["x-gateway-latency-ms"])


async def test_cache_bypass_header(env):
    await env.chat("bypass me")
    r = await env.client.post("/v1/chat/completions", headers={**env.h, "x-gateway-cache": "bypass"},
                              json={"model": "fast", "messages": [{"role": "user", "content": "bypass me"}]})
    assert r.headers["x-gateway-cache"] == "miss" and env.mock.state.calls["mock"] == 2


async def test_semantic_hit_and_guard(env):
    await env.chat("What is the capital of France?", temperature=0)
    hit = await env.chat("what is the capital of france", temperature=0)
    assert hit.headers["x-gateway-cache"] == "semantic" and float(hit.headers["x-gateway-similarity"]) >= 0.8
    miss = await env.chat("What is the capital of Germany?", temperature=0)
    assert miss.headers["x-gateway-cache"] == "miss"  # guard / similarity must stop a wrong-entity answer
    num = await env.chat("Add 2 and 3 please", temperature=0)
    num2 = await env.chat("Add 2 and 4 please", temperature=0)
    assert num.headers["x-gateway-cache"] == "miss" and num2.headers["x-gateway-cache"] == "miss"


async def test_high_temperature_not_cached(env):
    await env.chat("random poem", temperature=1.0)
    r = await env.chat("random poem", temperature=1.0)
    assert r.headers["x-gateway-cache"] == "miss"


async def test_tenant_isolation_of_cache(env):
    await env.chat("secret question")
    k = await env.client.post("/admin/keys", headers={"Authorization": "Bearer adm"}, json={"name": "other"})
    other = {"Authorization": f"Bearer {k.json()['key']}"}
    r = await env.client.post("/v1/chat/completions", headers=other, json={"model": "fast", "messages": [{"role": "user", "content": "secret question"}]})
    assert r.status_code == 200 and r.headers["x-gateway-cache"] == "miss"


async def test_fallback_on_provider_failure(env):
    r = await env.chat("hi there", model="resilient")
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "mock2" and r.headers["x-gateway-fallbacks"] == "1"


async def test_hedge_beats_slow_primary(env):
    t = time.perf_counter()
    r = await env.chat("hedge me", model="hedged")
    dt = time.perf_counter() - t
    assert r.status_code == 200 and r.headers["x-gateway-hedged"] == "1" and r.headers["x-gateway-provider"] == "mock2"
    assert dt < 1.0  # primary takes 1.5s


async def test_cascade_escalates_on_unsure_answer(env):
    r = await env.chat("hard question", model="cascade")
    assert r.status_code == 200 and r.headers["x-gateway-model"] == "mock" and r.headers["x-gateway-provider"] == "mock2"
    assert "not sure" not in r.json()["choices"][0]["message"]["content"]
    m = (await env.client.get("/metrics")).text
    assert 'gateway_cascade_escalations_total{reason="low_confidence",route="cascade"} 1.0' in m


async def test_all_fail_then_breaker_opens(env):
    codes = []
    for i in range(6):
        r = await env.chat(f"q{i}", model="alwaysfail")
        codes.append(r.status_code)
    assert codes[0] == 502 and codes[-1] == 503  # breaker (3 failures) opens -> fast 503
    assert env.gw.router.breakers["mock"].state == "open"


async def test_client_error_is_not_retried(env):
    r = await env.chat("bad", model="badreq")
    assert r.status_code == 400 and env.mock.state.calls.get("mock", 0) == 0
    assert env.mock.state.calls["mock-fail-400"] == 1 and "mock" not in env.mock.state.calls


async def test_singleflight_coalesces_identical_requests(env):
    rs = await asyncio.gather(*[env.chat("thundering herd", model="slow") for _ in range(8)])
    layers = sorted(r.headers["x-gateway-cache"] for r in rs)
    assert all(r.status_code == 200 for r in rs)
    assert env.mock.state.calls["mock-slow-300"] == 1
    assert layers.count("miss") == 1 and layers.count("coalesced") == 7


async def test_pii_never_reaches_upstream(env):
    await env.chat("my email is jane@corp.com and phone 9876543210")
    sent = json.dumps(env.mock.state.bodies[-1])
    assert "jane@corp.com" not in sent and "9876543210" not in sent and "[EMAIL]" in sent


async def test_streaming_and_replay_from_cache(env):
    body = {"model": "fast", "stream": True, "messages": [{"role": "user", "content": "stream please"}]}
    r1 = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r1.status_code == 200 and r1.headers["x-gateway-cache"] == "miss"
    lines = [ln for ln in r1.text.split("\n\n") if ln.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    text = "".join(json.loads(ln[5:])["choices"][0]["delta"].get("content", "") for ln in lines[:-1] if json.loads(ln[5:]).get("choices"))
    assert text.startswith("Mock answer")
    assert not any('"choices":[]' in ln for ln in lines)  # usage-only chunk hidden unless requested
    r2 = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r2.headers["x-gateway-cache"] == "exact"
    lines2 = [ln for ln in r2.text.split("\n\n") if ln.startswith("data:")]
    text2 = "".join(json.loads(ln[5:])["choices"][0]["delta"].get("content", "") for ln in lines2[:-1] if json.loads(ln[5:]).get("choices"))
    assert text2.strip() == text.strip()
    assert env.mock.state.calls["mock"] == 1
    r3 = await env.client.post("/v1/chat/completions", headers=env.h, json={**body, "stream_options": {"include_usage": True}})
    assert '"usage"' in r3.text and r3.text.rstrip().endswith("[DONE]")


async def test_rate_limit_and_budget(env):
    k = await env.client.post("/admin/keys", headers={"Authorization": "Bearer adm"}, json={"name": "tiny", "rpm": 3, "daily_tokens": 50})
    h = {"Authorization": f"Bearer {k.json()['key']}"}
    codes = [(await env.client.post("/v1/chat/completions", headers=h, json={"model": "fast", "messages": [{"role": "user", "content": f"q{i}"}]})).status_code for i in range(5)]
    assert codes.count(200) >= 1 and 429 in codes
    r = await env.client.post("/v1/chat/completions", headers=h, json={"model": "fast", "messages": [{"role": "user", "content": "again"}]})
    assert r.status_code == 429 and "Retry-After" in r.headers


async def test_budget_exceeded(env):
    k = await env.client.post("/admin/keys", headers={"Authorization": "Bearer adm"}, json={"name": "budget", "daily_tokens": 10})
    h = {"Authorization": f"Bearer {k.json()['key']}"}
    r1 = await env.client.post("/v1/chat/completions", headers=h, json={"model": "fast", "messages": [{"role": "user", "content": "first"}]})
    r2 = await env.client.post("/v1/chat/completions", headers=h, json={"model": "fast", "messages": [{"role": "user", "content": "second"}]})
    assert r1.status_code == 200 and r2.status_code == 429 and r2.json()["error"]["code"] == "budget_exceeded"


async def test_admin_key_lifecycle(env):
    adm = {"Authorization": "Bearer adm"}
    assert (await env.client.post("/admin/keys", json={"name": "x"})).status_code == 401
    k = (await env.client.post("/admin/keys", headers=adm, json={"name": "alice"})).json()
    h = {"Authorization": f"Bearer {k['key']}"}
    assert (await env.client.get("/v1/models", headers=h)).status_code == 200
    assert (await env.client.delete(f"/admin/keys/{k['id']}", headers=adm)).status_code == 200
    assert (await env.client.get("/v1/models", headers=h)).status_code == 401
    listed = (await env.client.get("/admin/keys", headers=adm)).json()
    assert listed[0]["name"] == "alice" and "key" not in listed[0] and listed[0]["active"] is False


async def test_usage_persisted_and_summarised(env):
    await env.chat("log me")
    await env.chat("log me")
    await env.gw.recorder.flush()
    summ = (await env.client.get("/admin/usage", headers={"Authorization": "Bearer adm"})).json()
    layers = {s["cache_layer"]: s for s in summ}
    assert layers["miss"]["requests"] == 1 and layers["exact"]["requests"] == 1 and layers["exact"]["avoided_usd"] > 0


async def test_public_stats_metrics_health_demo(env):
    assert (await env.client.get("/healthz")).json()["status"] == "ok"
    d1 = await env.client.post("/demo/chat", json={"prompt": "What is a gateway?"})
    assert d1.status_code == 200 and d1.json()["cache"] == "miss"
    d2 = await env.client.post("/demo/chat", json={"prompt": "What is a gateway?"})
    assert d2.json()["cache"] == "exact"
    assert (await env.client.post("/demo/chat", json={"prompt": ""})).status_code == 400
    await env.client.post("/demo/chat", json={"prompt": "third"})
    assert (await env.client.post("/demo/chat", json={"prompt": "fourth"})).status_code == 429  # 3/min per IP
    s = (await env.client.get("/public/stats")).json()
    assert s["cache"]["exact"] == 1 and s["requests"] >= 3 and "mock" in s["providers"]
    m = (await env.client.get("/metrics")).text
    assert "gateway_requests_total" in m and "gateway_cache_events_total" in m and "gateway_breaker_state" in m
    assert (await env.client.get("/")).status_code == 200


async def test_oversized_and_invalid_body(env):
    r = await env.client.post("/v1/chat/completions", headers=env.h, content=b"{not json")
    assert r.status_code == 400
    big = {"model": "fast", "messages": [{"role": "user", "content": "x" * 300_000}]}
    assert (await env.client.post("/v1/chat/completions", headers=env.h, json=big)).status_code == 413

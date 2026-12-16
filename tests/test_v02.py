import json

import httpx
from conftest import make_cfg

from gateway.app import create_app
from gateway.cache import lexical_guard, semantic_text
from gateway.config import Settings
from gateway.mock_upstream import create_mock_app
from gateway.router import validate_response

ADM = {"Authorization": "Bearer adm"}


# ---------------------------------------------------------------- budgets survive restarts
def _boot(tmp_path):
    mock = create_mock_app(ttft_ms=1, token_ms=0, n_tokens=12)
    clients = {n: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/") for n in ("mock", "mock2")}
    st = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/b.db", bootstrap_key="gw_test_key", admin_key="adm",
                  usage_flush_interval_s=3600, config_path="x")
    return create_app(st, make_cfg(), clients)


async def test_daily_budget_survives_restart(tmp_path):
    body = lambda q: {"model": "fast", "messages": [{"role": "user", "content": q}]}  # noqa: E731
    app1 = _boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://g") as c:
            key = (await c.post("/admin/keys", headers=ADM, json={"name": "tiny", "daily_tokens": 10})).json()["key"]
            h = {"Authorization": f"Bearer {key}"}
            assert (await c.post("/v1/chat/completions", headers=h, json=body("first"))).status_code == 200
    # process "restarts": new app, new empty in-memory store, same database
    app2 = _boot(tmp_path)
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://g") as c:
            r = await c.post("/v1/chat/completions", headers=h, json=body("second"))
            assert r.status_code == 429 and r.json()["error"]["code"] == "budget_exceeded"


# ---------------------------------------------------------------- streaming for cascade / adaptive
def _sse_text(r) -> str:
    lines = [ln for ln in r.text.split("\n\n") if ln.startswith("data:") and ln != "data: [DONE]"]
    return "".join(json.loads(ln[5:])["choices"][0]["delta"].get("content", "") for ln in lines if json.loads(ln[5:]).get("choices"))


async def test_cascade_route_supports_stream_true_with_validation(env):
    body = {"model": "cascade", "stream": True, "messages": [{"role": "user", "content": "hard question"}]}
    r = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r.status_code == 200 and r.headers["x-gateway-buffered-stream"] == "1"
    assert r.headers["x-gateway-model"] == "mock" and r.text.rstrip().endswith("[DONE]")   # escalated past the 'unsure' small model
    assert "not sure" not in _sse_text(r) and _sse_text(r).startswith("Mock answer")


async def test_adaptive_stream_simple_is_buffered_complex_is_live(env):
    simple = await env.client.post("/v1/chat/completions", headers=env.h, json={
        "model": "adaptive", "stream": True, "messages": [{"role": "user", "content": "What is the capital of France?"}]})
    assert simple.headers["x-gateway-buffered-stream"] == "1" and simple.headers["x-gateway-model"] == "mock-small"
    hard = await env.client.post("/v1/chat/completions", headers=env.h, json={
        "model": "adaptive", "stream": True, "messages": [{"role": "user", "content": "Please analyze caching step by step"}]})
    assert "x-gateway-buffered-stream" not in hard.headers and hard.headers["x-gateway-model"] == "mock-large"


async def test_buffered_stream_result_is_cached(env):
    body = {"model": "cascade", "stream": True, "messages": [{"role": "user", "content": "cache me please"}]}
    await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    again = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert again.headers["x-gateway-cache"] == "exact"


# ---------------------------------------------------------------- tool calls and multimodal text in the cache
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]


async def test_tool_call_responses_are_cached_exactly(env):
    a = await env.chat("weather in Kolkata?", model="tooly", tools=TOOLS)
    b = await env.chat("weather in Kolkata?", model="tooly", tools=TOOLS)
    assert a.headers["x-gateway-cache"] == "miss" and b.headers["x-gateway-cache"] == "exact"
    assert b.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert env.mock.state.calls["mock-tool"] == 1
    other = await env.chat("weather in Kolkata?", model="tooly", tools=[{"type": "function", "function": {"name": "other"}}])
    assert other.headers["x-gateway-cache"] == "miss"   # a different tool list is a different request


async def test_stream_with_tools_bypasses_cache(env):
    body = {"model": "tooly", "stream": True, "tools": TOOLS, "messages": [{"role": "user", "content": "weather?"}]}
    r1 = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    r2 = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r1.headers["x-gateway-cache"] == "miss" and r2.headers["x-gateway-cache"] == "miss"


async def test_multimodal_text_parts_and_data_uri_images(env):
    text_parts = [{"type": "text", "text": "describe this"}]
    img = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
    remote = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
    for content, expect in ((text_parts, "exact"), (img, "exact"), (remote, "miss")):
        first = await env.client.post("/v1/chat/completions", headers=env.h, json={"model": "fast", "messages": [{"role": "user", "content": content}]})
        second = await env.client.post("/v1/chat/completions", headers=env.h, json={"model": "fast", "messages": [{"role": "user", "content": content}]})
        assert first.status_code == 200 and second.headers["x-gateway-cache"] == expect


def test_cascade_validator_accepts_tool_calls():
    data = {"choices": [{"message": {"content": None, "tool_calls": [{"id": "x"}]}, "finish_reason": "tool_calls"}]}
    assert validate_response(data, {})[0] is True


# ---------------------------------------------------------------- non-English safe mode
def test_semantic_layer_skips_non_latin_scripts():
    req = lambda t: {"messages": [{"role": "user", "content": t}]}  # noqa: E731
    assert semantic_text(req("What is the capital of France?"), 1)
    assert semantic_text(req("¿Cuál es la capital de España?"), 1)          # Latin script: allowed
    assert semantic_text(req("भारत की राजधानी क्या है?"), 1) is None          # Devanagari: exact cache only
    assert semantic_text(req("中国的首都是哪里？"), 1) is None
    assert semantic_text({"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}, 1) is None


def test_guard_unicode_digits_and_multilingual_negation():
    assert lexical_guard("Add 2 and 3", "Add ٢ and ٣")           # Arabic-Indic digits normalise to ASCII
    assert lexical_guard("Add 2 and 3", "Add २ and ३")           # Devanagari digits
    assert not lexical_guard("Add 2 and 3", "Add २ and ४")
    assert not lexical_guard("puedo hacerlo", "no puedo hacerlo")  # Spanish negation
    assert not lexical_guard("ich kann das", "ich kann das nicht")  # German negation
    assert not lexical_guard("kya yeh theek hai", "kya yeh theek nahi hai")  # Hinglish negation

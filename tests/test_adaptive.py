import pytest

from gateway.complexity import classify


@pytest.mark.parametrize("prompt", [
    "What is the capital of France?", "Explain what a cache is in one sentence.", "Translate 'thank you' to Spanish.",
    "How many days are in a leap year?", "Write a haiku about autumn",
])
def test_simple_prompts(prompt):
    assert classify({"messages": [{"role": "user", "content": prompt}]})[0] == "simple"


@pytest.mark.parametrize("prompt,reason", [
    ("Please analyze the trade-offs between microservices and monoliths", "keyword"),
    ("Solve this step by step: 3x + 5 = 20", "keyword"),
    ("Write a Python function to check prime numbers", "keyword"),
    ("Design a rate limiter for an API", "keyword"),
    ("x " * 400, "long_prompt"),
    ("Fix this:\n```python\nprint(1)\n```", "code"),
    ("What is a? What is b? What is c?", "multi_question"),
])
def test_complex_prompts(prompt, reason):
    label, reasons = classify({"messages": [{"role": "user", "content": prompt}]})
    assert label == "complex" and any(r.startswith(reason) for r in reasons)


def test_structured_and_long_conversation_are_complex():
    m = [{"role": "user", "content": "hi"}]
    assert classify({"messages": m, "tools": [{}]})[0] == "complex"
    assert classify({"messages": m * 8})[0] == "complex"
    assert classify({"messages": m, "response_format": {"type": "json_object"}})[0] == "simple"


def test_design_and_does_not_trigger():
    assert classify({"messages": [{"role": "user", "content": "I like design and art"}]})[0] == "simple"


async def test_simple_goes_to_small_model_only(env):
    r = await env.chat("What is the capital of France?", model="adaptive")
    assert r.headers["x-gateway-model"] == "mock-small"
    assert "mock-large" not in env.mock.state.calls


async def test_complex_goes_straight_to_large_model(env):
    r = await env.chat("Please analyze the trade-offs of caching step by step", model="adaptive")
    assert r.headers["x-gateway-model"] == "mock-large" and r.headers["x-gateway-provider"] == "mock2"
    assert "mock-small" not in env.mock.state.calls


async def test_simple_escalates_when_small_model_is_unsure(env):
    r = await env.chat("What is the meaning of life?", model="adaptive_unsure")
    assert r.headers["x-gateway-model"] == "mock-large"
    assert env.mock.state.calls["mock-unsure-small"] == 1


async def test_adaptive_streaming_complex_uses_large(env):
    body = {"model": "adaptive", "stream": True, "messages": [{"role": "user", "content": "Design a cache architecture"}]}
    r = await env.client.post("/v1/chat/completions", headers=env.h, json=body)
    assert r.status_code == 200 and r.headers["x-gateway-model"] == "mock-large"


async def test_routing_decisions_exported(env):
    await env.chat("hello there", model="adaptive")
    await env.chat("analyze this deeply", model="adaptive")
    m = (await env.client.get("/metrics")).text
    assert 'gateway_routing_decisions_total{decision="simple",route="adaptive"} 1.0' in m
    assert 'gateway_routing_decisions_total{decision="complex",route="adaptive"} 1.0' in m


def _overhead_count(metrics_text: str) -> float:
    for ln in metrics_text.splitlines():
        if ln.startswith('gateway_overhead_seconds_count{cache="miss"}'):
            return float(ln.split()[-1])
    return 0.0


async def test_overhead_metric_excludes_failovers_hedges_and_escalations(env):
    await env.chat("plain request", model="fast")
    base = _overhead_count((await env.client.get("/metrics")).text)
    assert base == 1.0
    await env.chat("failover request", model="resilient")
    await env.chat("hedged request", model="hedged")
    await env.chat("what is life", model="adaptive_unsure")
    assert _overhead_count((await env.client.get("/metrics")).text) == base
    await env.chat("another plain request", model="fast")
    assert _overhead_count((await env.client.get("/metrics")).text) == base + 1

import asyncio

import pytest

from gateway.breaker import CircuitBreaker
from gateway.providers import UpstreamError, _raise_for_status, parse_retry_after


@pytest.mark.parametrize("value,expected", [("12", 12.0), ("0.5", 0.5), ("0", None), ("-3", None), (None, None),
                                            ("Wed, 21 Oct 2026 07:28:00 GMT", None), ("soon", None)])
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value) == expected


def test_upstream_error_reasons():
    assert UpstreamError("x", status=429, kind="transient").reason == "rate_limited"
    assert UpstreamError("x", status=503, kind="transient").reason == "server_error"
    assert UpstreamError("x", status=401, kind="auth").reason == "auth"
    assert UpstreamError("x", status=400, kind="client").reason == "client"
    assert UpstreamError("x", reason="timeout").reason == "timeout"
    with pytest.raises(UpstreamError) as ei:
        _raise_for_status(429, b'{"error":{"message":"slow down"}}', "groq", {"retry-after": "90"})
    assert ei.value.retry_after == 90.0 and ei.value.reason == "rate_limited"


def test_breaker_retry_after_opens_immediately_and_is_capped():
    now = [0.0]
    b = CircuitBreaker(failures=5, window_s=30, cooldown_s=20, clock=lambda: now[0])
    b.failure(retry_after=120)                      # one 429 with Retry-After: no need to wait for 5 failures
    assert b.state == "open" and not b.allow() and 119 <= b.retry_in() <= 120
    now[0] = 100
    assert not b.allow()                            # still inside the 120 s window (default cooldown is only 20 s)
    now[0] = 121
    assert b.allow() and b.state == "half_open"
    b.success()
    assert b.state == "closed" and b.retry_in() == 0
    b.failure(retry_after=10**6)
    assert b.retry_in() <= 900                      # never blocks for more than 15 minutes
    b.success()                                     # a call that started before the 429 finishing late...
    assert b.state == "open" and b.retry_in() > 800  # ...must not shorten the block
    now[0] = 121 + 901
    assert b.allow() and b.state == "half_open"
    b.success()
    assert b.state == "closed"
    b.failure(retry_after=None)                     # ordinary failures still follow the threshold
    assert b.state == "closed"


async def test_429_with_retry_after_blocks_only_that_model(env):
    for i in range(4):
        r = await env.chat(f"rl {i}", model="ratelimited")
        assert r.status_code == 200 and r.headers["x-gateway-model"] == "mock"
    assert env.mock.state.calls["mock-fail-429-ra-120"] == 1          # skipped after the first 429
    assert env.gw.router.breakers["mock"].state == "closed"           # the provider itself is healthy
    limited = (await env.client.get("/public/stats")).json()["providers"]["mock"]["rate_limited"]
    assert len(limited) == 1 and limited[0]["model"] == "mock-fail-429-ra-120" and 100 <= limited[0]["retry_in_s"] <= 120
    metrics = (await env.client.get("/metrics")).text
    assert 'reason="rate_limited"' in metrics and 'provider="mock/mock-fail-429-ra-120"' in metrics


async def test_429_without_retry_after_follows_the_failure_threshold(env):
    for i in range(6):
        assert (await env.chat(f"plain {i}", model="ratelimited_plain")).status_code == 200
    assert env.mock.state.calls["mock-fail-429"] == 3                 # breaker_failures=3, then skipped


async def test_rate_limited_model_is_probed_again_after_the_window(env):
    await env.chat("first", model="ratelimited_short")
    await env.chat("second", model="ratelimited_short")
    assert env.mock.state.calls["mock-fail-429-ra-1"] == 1
    await asyncio.sleep(1.2)
    r = await env.chat("third", model="ratelimited_short")
    assert r.status_code == 200 and env.mock.state.calls["mock-fail-429-ra-1"] == 2   # half-open probe


async def test_streaming_also_skips_a_rate_limited_model(env):
    body = {"model": "ratelimited", "stream": True, "messages": [{"role": "user", "content": "stream rl"}]}
    for _ in range(2):
        r = await env.client.post("/v1/chat/completions", headers=env.h, json={**body, "messages": [{"role": "user", "content": f"s{_}"}]})
        assert r.status_code == 200 and r.headers["x-gateway-model"] == "mock"
    assert env.mock.state.calls["mock-fail-429-ra-120"] == 1

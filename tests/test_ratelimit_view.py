import asyncio


def _limited(stats):
    return stats["providers"]["mock"]["rate_limited"]


async def test_expired_pause_is_not_listed_and_retry_after_is_reported(env):
    await env.chat("trip it", model="ratelimited_short")                 # 429 with Retry-After: 1
    d = (await env.client.get("/public/stats")).json()
    assert len(_limited(d)) == 1 and _limited(d)[0]["retry_after_s"] == 1.0
    await asyncio.sleep(1.2)
    d = (await env.client.get("/public/stats")).json()
    assert _limited(d) == []                                             # no stale "paused for 0s" entry


async def test_startup_warmup_does_not_pollute_stats(env):
    d = (await env.client.get("/public/stats")).json()
    assert d["latency_ms"]["embed_p50"] is None and d["requests"] == 0

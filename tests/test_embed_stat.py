async def test_similarity_check_time_is_reported(env):
    d0 = (await env.client.get("/public/stats")).json()["latency_ms"]
    assert d0["embed_p50"] is None
    await env.chat("a question that needs a similarity lookup")
    d1 = (await env.client.get("/public/stats")).json()["latency_ms"]
    assert d1["embed_p50"] is not None and d1["embed_p50"] >= 0
    assert "gateway_embed_seconds_count 1.0" in (await env.client.get("/metrics")).text

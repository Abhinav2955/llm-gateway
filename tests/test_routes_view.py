async def test_public_stats_lists_fallback_pools_and_version(env):
    d = (await env.client.get("/public/stats")).json()
    routes = {r["name"]: r for r in d["routes"]}
    assert routes["pooled_fallback"]["fallback"] == ["mock2/mock"]
    assert routes["fast"]["fallback"] == []
    assert d["config"]["version"] == "0.2.1"
    assert (await env.client.get("/healthz")).json()["version"] == "0.2.1"

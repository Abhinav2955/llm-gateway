async def test_hidden_provider_and_route_are_not_public(env):
    d = (await env.client.get("/public/stats")).json()
    assert "internal" not in d["providers"] and "mock" in d["providers"]
    assert "internal_demo" not in {r["name"] for r in d["routes"]} and "fast" in {r["name"] for r in d["routes"]}
    ids = {m["id"] for m in (await env.client.get("/v1/models", headers=env.h)).json()["data"]}
    assert "internal_demo" not in ids and "fast" in ids


async def test_hidden_route_is_still_callable_by_name(env):
    # hidden = not advertised; the route itself keeps working (used for the live failover demo)
    r = await env.client.post("/v1/chat/completions", headers=env.h, json={"model": "internal_demo", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code in (200, 502, 503)          # it is routed (not 404 model_not_found)
    assert r.json().get("error", {}).get("code") != "model_not_found"

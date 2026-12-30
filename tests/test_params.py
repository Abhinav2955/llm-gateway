from gateway.config import GatewayConfig, TargetCfg


def _sent(env, model="mock"):
    return [b for b in env.mock.state.bodies if b.get("model") == model]


async def test_target_params_are_sent_upstream(env):
    r = await env.chat("what is up", model="effort")
    assert r.status_code == 200 and _sent(env)[-1]["reasoning_effort"] == "low"


async def test_client_value_overrides_the_target_default(env):
    await env.chat("override me", model="effort", reasoning_effort="high")
    assert _sent(env)[-1]["reasoning_effort"] == "high"


async def test_params_are_not_sent_to_other_targets_or_routes(env):
    await env.chat("plain route", model="fast")
    assert "reasoning_effort" not in _sent(env)[-1]


async def test_cache_separates_different_reasoning_effort(env):
    a = await env.chat("same words", model="effort", reasoning_effort="low")
    b = await env.chat("same words", model="effort", reasoning_effort="high")
    c = await env.chat("same words", model="effort", reasoning_effort="high")
    assert a.headers["x-gateway-cache"] == "miss" and b.headers["x-gateway-cache"] == "miss"   # not served each other's answer
    assert c.headers["x-gateway-cache"] == "exact"


def test_params_default_to_empty_and_load_from_yaml(tmp_path):
    assert TargetCfg(provider="p", model="m").params == {}
    f = tmp_path / "c.yaml"
    f.write_text("providers: [{name: p, base_url: 'http://x/v1'}]\n"
                 "routes: [{name: r, targets: [{provider: p, model: m, params: {reasoning_effort: low}}]}]")
    assert GatewayConfig.load(f).routes[0].targets[0].params == {"reasoning_effort": "low"}

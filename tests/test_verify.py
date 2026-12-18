import pytest

from gateway.embedder import HashEmbedder
from gateway.verify import answers_agree


@pytest.mark.parametrize("a,b,expected", [
    ("391", "The result is 391.", True),
    ("17 x 23 = 391", "391", True),
    ("391", "392", False),
    ("Paris.", "paris", True),
    ("Paris", "Lyon", False),
    ("The answer is 24", "It is probably Paris", False),
    ("", "something", False),
    ("1,000 people", "1000 people", True),
])
async def test_answers_agree_short_and_numeric(a, b, expected):
    assert await answers_agree(a, b) is expected


async def test_answers_agree_long_uses_embedder_or_overlap():
    a = "A cache stores recent results so repeated requests are served faster without recomputing them."
    b = "A cache keeps recent results so that repeated requests are served faster without recomputing."
    c = "Photosynthesis converts sunlight, water and carbon dioxide into glucose and oxygen in plants."
    assert await answers_agree(a, b, HashEmbedder(), 0.6)
    assert not await answers_agree(a, c, HashEmbedder(), 0.6)
    assert await answers_agree(a, b, None) and not await answers_agree(a, c, None)


async def test_inconsistent_small_model_is_escalated(env):
    r = await env.chat("what is 17 times 23", model="verified")
    assert r.status_code == 200 and r.headers["x-gateway-model"] == "mock-large"
    assert 'gateway_cascade_escalations_total{reason="disagree",route="verified"} 1.0' in (await env.client.get("/metrics")).text
    assert env.mock.state.calls["mock-variable"] == 2          # original + verification sample, run in parallel


async def test_consistent_small_model_is_kept_but_sample_is_billed(env):
    r = await env.chat("what is the capital of France", model="verified_ok")
    assert r.headers["x-gateway-model"] == "mock-small"
    assert "mock-large" not in env.mock.state.calls
    u = r.json()["usage"]
    single = (u["prompt_tokens"] * 0.1 + u["completion_tokens"] * 0.2) / 1e6
    assert float(r.headers["x-gateway-cost-usd"]) == pytest.approx(2 * single, abs=1.1e-6)   # two samples billed
    assert env.mock.state.calls["mock-small"] == 2


async def test_rejected_cascade_attempts_are_billed(env):
    r = await env.chat("hard question", model="cascade")     # small model is 'unsure' -> rejected -> large answers
    u = r.json()["usage"]
    large_only = (u["prompt_tokens"] * 1 + u["completion_tokens"] * 2) / 1e6
    assert float(r.headers["x-gateway-cost-usd"]) > large_only   # includes the wasted small-model call


async def test_verification_cost_reaches_usage_log_and_cache_entry(env):
    r = await env.chat("what is the capital of Spain", model="verified_ok")
    again = await env.chat("what is the capital of Spain", model="verified_ok")
    assert again.headers["x-gateway-cache"] == "exact"
    await env.gw.recorder.flush()
    summ = {s["cache_layer"]: s for s in (await env.client.get("/admin/usage", headers={"Authorization": "Bearer adm"})).json()}
    assert summ["miss"]["cost_usd"] == pytest.approx(float(r.headers["x-gateway-cost-usd"]), abs=1.1e-6)
    assert summ["exact"]["avoided_usd"] == pytest.approx(summ["miss"]["cost_usd"], abs=1.1e-6)   # a hit avoids the full cost incl. verification

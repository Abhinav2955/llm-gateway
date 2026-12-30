import httpx
import pytest

from gateway.app import create_app
from gateway.config import GatewayConfig, Settings
from gateway.mock_upstream import create_mock_app

BASE = {
    "providers": [{"name": "mock", "base_url": "http://mock/v1"}, {"name": "mock2", "base_url": "http://mock/v1"},
                  {"name": "internal", "base_url": "http://mock/v1", "hidden": True}],
    "routes": [
        {"name": "fast", "targets": [{"provider": "mock", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "resilient", "targets": [{"provider": "mock", "model": "mock-fail-500"}, {"provider": "mock2", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "hedged", "strategy": "hedge", "hedge_after_ms": 50, "adaptive_hedge": False,
         "targets": [{"provider": "mock", "model": "mock-slow-1500"}, {"provider": "mock2", "model": "mock"}]},
        {"name": "cascade", "strategy": "cascade",
         "targets": [{"provider": "mock", "model": "mock-unsure", "price_in": 0.1, "price_out": 0.2}, {"provider": "mock2", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "alwaysfail", "targets": [{"provider": "mock", "model": "mock-fail-500"}]},
        {"name": "badreq", "targets": [{"provider": "mock", "model": "mock-fail-400"}, {"provider": "mock2", "model": "mock"}]},
        {"name": "adaptive", "strategy": "adaptive",
         "targets": [{"provider": "mock", "model": "mock-small", "price_in": 0.05, "price_out": 0.08},
                     {"provider": "mock2", "model": "mock-large", "price_in": 0.6, "price_out": 0.8}]},
        {"name": "adaptive_unsure", "strategy": "adaptive",
         "targets": [{"provider": "mock", "model": "mock-unsure-small"}, {"provider": "mock2", "model": "mock-large"}]},
        {"name": "tooly", "targets": [{"provider": "mock", "model": "mock-tool", "price_in": 1, "price_out": 2}]},
        {"name": "verified", "strategy": "cascade", "verify": "agree",
         "targets": [{"provider": "mock", "model": "mock-variable", "price_in": 0.1, "price_out": 0.2},
                     {"provider": "mock2", "model": "mock-large", "price_in": 1, "price_out": 2}]},
        {"name": "verified_ok", "strategy": "cascade", "verify": "agree",
         "targets": [{"provider": "mock", "model": "mock-small", "price_in": 0.1, "price_out": 0.2},
                     {"provider": "mock2", "model": "mock-large", "price_in": 1, "price_out": 2}]},
        {"name": "pooled_fallback", "targets": [{"provider": "mock", "model": "mock-fail-500"}],
         "fallback": [{"provider": "mock2", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "pooled_healthy", "targets": [{"provider": "mock", "model": "mock"}],
         "fallback": [{"provider": "mock2", "model": "mock-large", "price_in": 1, "price_out": 2}]},
        {"name": "pooled_cascade", "strategy": "cascade",
         "targets": [{"provider": "mock", "model": "mock-fail-500"}, {"provider": "mock", "model": "mock-fail-503"}],
         "fallback": [{"provider": "mock2", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "pooled_adaptive", "strategy": "adaptive",
         "targets": [{"provider": "mock", "model": "mock-fail-500"}, {"provider": "mock", "model": "mock-fail-503"}],
         "fallback": [{"provider": "mock2", "model": "mock", "price_in": 1, "price_out": 2}]},
        {"name": "ratelimited", "targets": [{"provider": "mock", "model": "mock-fail-429-ra-120"}, {"provider": "mock", "model": "mock"}]},
        {"name": "ratelimited_short", "targets": [{"provider": "mock", "model": "mock-fail-429-ra-1"}, {"provider": "mock", "model": "mock"}]},
        {"name": "ratelimited_plain", "targets": [{"provider": "mock", "model": "mock-fail-429"}, {"provider": "mock", "model": "mock"}]},
        {"name": "internal_demo", "hidden": True, "targets": [{"provider": "internal", "model": "mock"}]},
        {"name": "effort", "targets": [{"provider": "mock", "model": "mock", "params": {"reasoning_effort": "low"}},
                                        {"provider": "mock2", "model": "mock-large"}]},
        {"name": "slow", "targets": [{"provider": "mock", "model": "mock-slow-300"}]},
    ],
    "cache": {"semantic_threshold": 0.8},
    "limits": {"default_rpm": 10000, "demo_ip_rpm": 3, "demo_ip_daily": 100, "demo_route": "fast"},
    "resilience": {"retry_backoff_ms": 1, "breaker_failures": 3, "breaker_cooldown_s": 30},
}


def make_cfg(**over) -> GatewayConfig:
    d = {**BASE, **over}
    return GatewayConfig.model_validate(d)


class Env:
    def __init__(self, client, gw, mock, app):
        self.client, self.gw, self.mock, self.app = client, gw, mock, app
        self.h = {"Authorization": "Bearer gw_test_key"}

    async def chat(self, content="hello", model="fast", **kw):
        body = {"model": model, "messages": [{"role": "user", "content": content}], **kw}
        return await self.client.post("/v1/chat/completions", json=body, headers=self.h)


@pytest.fixture
async def env(tmp_path):
    mock = create_mock_app(ttft_ms=5, token_ms=0, n_tokens=12)
    clients = {n: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/") for n in ("mock", "mock2")}
    settings = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/t.db", bootstrap_key="gw_test_key", admin_key="adm",
                        usage_flush_interval_s=0.2, config_path="unused")
    app = create_app(settings, make_cfg(), clients)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            yield Env(c, app.state.gw, mock, app)

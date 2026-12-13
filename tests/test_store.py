import fakeredis
import httpx
import pytest
from conftest import make_cfg

from gateway.app import create_app
from gateway.config import Settings
from gateway.mock_upstream import create_mock_app
from gateway.store import MemoryStore, RedisStore


def redis_store() -> RedisStore:
    s = RedisStore.__new__(RedisStore)
    s._r, s.errors = fakeredis.FakeAsyncRedis(decode_responses=True), 0
    return s


@pytest.mark.parametrize("make", [MemoryStore, redis_store])
async def test_store_contract(make):
    s = make()
    assert await s.get("a") is None
    await s.set("a", {"x": [1, 2]}, ttl=60)
    assert await s.get("a") == {"x": [1, 2]}
    assert await s.incr("n", 2, ttl=60) == 2 and await s.incr("n", 3, ttl=60) == 5
    await s.delete("a")
    assert await s.get("a") is None and await s.ping()


async def test_memory_store_ttl_and_lru():
    import asyncio

    s = MemoryStore(max_entries=2)
    await s.set("k", 1, ttl=0.05)
    await asyncio.sleep(0.1)
    assert await s.get("k") is None
    await s.set("a", 1)
    await s.set("b", 2)
    await s.set("c", 3)
    assert await s.get("a") is None and await s.get("c") == 3


async def test_redis_store_fails_open():
    class Boom:
        async def get(self, *a, **k): raise ConnectionError("down")
        incrby = set = delete = get
    s = RedisStore.__new__(RedisStore)
    s._r, s.errors = Boom(), 0
    assert await s.get("x") is None and await s.incr("x") == 0
    await s.set("x", 1)
    assert s.errors == 3


async def test_gateway_runs_on_redis_store(tmp_path):
    mock = create_mock_app(ttft_ms=1, token_ms=0, n_tokens=8)
    clients = {n: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/") for n in ("mock", "mock2")}
    st = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/r.db", bootstrap_key="k", config_path="x")
    app = create_app(st, make_cfg(), clients, store=redis_store())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
            body = {"model": "fast", "messages": [{"role": "user", "content": "via redis"}]}
            h = {"Authorization": "Bearer k"}
            a = await c.post("/v1/chat/completions", json=body, headers=h)
            b = await c.post("/v1/chat/completions", json=body, headers=h)
            assert a.headers["x-gateway-cache"] == "miss" and b.headers["x-gateway-cache"] == "exact"
            assert (await c.get("/readyz")).json()["store_kind"] == "redis"

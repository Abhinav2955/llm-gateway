import time

import fakeredis
import httpx
import numpy as np
import pytest
from conftest import make_cfg

from gateway.app import create_app
from gateway.config import Settings
from gateway.mock_upstream import create_mock_app
from gateway.store import MemoryStore, RedisStore

ADM = {"Authorization": "Bearer adm"}
H = {"Authorization": "Bearer gw_test_key"}


def boot(tmp_path, persist=True, **settings):
    mock = create_mock_app(ttft_ms=1, token_ms=0, n_tokens=12)
    clients = {n: httpx.AsyncClient(transport=httpx.ASGITransport(app=mock), base_url="http://mock/v1/") for n in ("mock", "mock2")}
    st = Settings(database_url=f"sqlite+aiosqlite:///{tmp_path}/p.db", bootstrap_key="gw_test_key", admin_key="adm",
                  usage_flush_interval_s=3600, config_path="x", cache_persist=persist, **settings)
    return create_app(st, make_cfg(), clients), mock


async def ask(app, content, key=H, model="fast", **kw):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://g") as c:
        return await c.post("/v1/chat/completions", headers=key,
                            json={"model": model, "temperature": 0, "messages": [{"role": "user", "content": content}], **kw})


async def test_exact_and_semantic_entries_survive_restart(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        assert (await ask(app1, "What is the capital of France?")).headers["x-gateway-cache"] == "miss"
    app2, mock2 = boot(tmp_path)           # restart: empty memory, same database
    async with app2.router.lifespan_context(app2):
        same = await ask(app2, "What is the capital of France?")
        para = await ask(app2, "what is the capital of france")
        assert same.headers["x-gateway-cache"] == "exact" and para.headers["x-gateway-cache"] == "semantic"
        assert "mock" not in mock2.state.calls                         # nothing reached the upstream
        assert (await ask(app2, "What is the capital of Germany?")).headers["x-gateway-cache"] == "miss"   # guard still applies


async def test_persistence_is_off_by_default(tmp_path):
    app1, _ = boot(tmp_path, persist=False)
    async with app1.router.lifespan_context(app1):
        await ask(app1, "off by default")
        assert await app1.state.gw.db.load_cache_entries(100) == []
    app2, mock2 = boot(tmp_path, persist=False)
    async with app2.router.lifespan_context(app2):
        assert (await ask(app2, "off by default")).headers["x-gateway-cache"] == "miss"


async def test_tenant_isolation_after_restart(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        await ask(app1, "tenant secret question")
    app2, _ = boot(tmp_path)
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://g") as c:
            k = (await c.post("/admin/keys", headers=ADM, json={"name": "other"})).json()["key"]
        other = await ask(app2, "tenant secret question", key={"Authorization": f"Bearer {k}"})
        assert other.status_code == 200 and other.headers["x-gateway-cache"] == "miss"


async def test_expired_rows_and_foreign_embedder_rows_are_not_loaded(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        gw = app1.state.gw
        now = time.time()
        entry = {"response": {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]},
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "cost_usd": 0.0, "provider": "p", "model": "m", "created": now}
        emb = np.ones(512, dtype=np.float32).tobytes()
        await gw.db.insert_cache_entries([
            dict(ekey="ec:expired", tenant="t", route="fast", partition=None, prompt_text=None, embedder=None, embedding=None,
                 entry=entry, created_ts=now - 7200, expires_ts=now - 3600),
            dict(ekey="ec:foreign", tenant="t", route="fast", partition="part", prompt_text="hello", embedder="fastembed",
                 embedding=emb, entry=entry, created_ts=now, expires_ts=now + 3600),
        ])
    app2, _ = boot(tmp_path)
    async with app2.router.lifespan_context(app2):
        gw = app2.state.gw
        assert await gw.store.get("ec:expired") is None        # expired: ignored
        assert await gw.store.get("ec:foreign") is not None    # exact layer is embedder-independent
        assert len(gw.sem) == 0                                # semantic row came from another embedder: skipped


async def test_purge_endpoint_clears_memory_and_database(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        await ask(app1, "forget me")
        await app1.state.gw._flush_cache()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://g") as c:
            assert (await c.delete("/admin/cache")).status_code == 401
            r = (await c.delete("/admin/cache", headers=ADM)).json()
        assert r["db_rows_deleted"] == 1 and r["exact_entries_cleared"] == 1 and r["semantic_entries_cleared"] == 1
        assert await app1.state.gw.db.load_cache_entries(10) == []
        assert (await ask(app1, "forget me")).headers["x-gateway-cache"] == "miss"   # asking again re-caches it, correctly


async def test_purged_entries_do_not_come_back_after_restart(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        await ask(app1, "forget me for good")
        await app1.state.gw._flush_cache()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://g") as c:
            await c.delete("/admin/cache", headers=ADM)
    app2, _ = boot(tmp_path)
    async with app2.router.lifespan_context(app2):
        assert (await ask(app2, "forget me for good")).headers["x-gateway-cache"] == "miss"


async def test_public_stats_reports_persist_flag(tmp_path):
    app1, _ = boot(tmp_path)
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app1), base_url="http://g") as c:
            assert (await c.get("/public/stats")).json()["config"]["cache_persist"] is True


@pytest.mark.parametrize("make", [MemoryStore, lambda: _redis()])
async def test_store_clear_prefix(make):
    s = make()
    await s.set("ec:a", 1)
    await s.set("ec:b", 2)
    await s.set("rl:x", 3)
    assert await s.clear_prefix("ec:") == 2
    assert await s.get("ec:a") is None and await s.get("rl:x") == 3


def _redis():
    s = RedisStore.__new__(RedisStore)
    s._r, s.errors = fakeredis.FakeAsyncRedis(decode_responses=True), 0
    return s

import time

from gateway.breaker import CircuitBreaker, LatencyStats, RetryBudget
from gateway.cache import SemanticCache, is_cacheable, lexical_guard, semantic_text
from gateway.config import normalize_db_url
from gateway.embedder import HashEmbedder
from gateway.guardrails import mask_messages, mask_text


def test_guard_blocks_entity_number_negation_swaps():
    assert lexical_guard("What is the capital of France?", "Tell me France's capital city")
    assert not lexical_guard("What is the capital of France?", "What is the capital of Germany?")
    assert not lexical_guard("Add 2 and 3", "Add 2 and 4")
    assert not lexical_guard("Is Python good for ML?", "Is Python not good for ML?")
    assert lexical_guard("how do i reverse a list in Python", "reverse a list in python how")


def test_pii_masking():
    t, c = mask_text("mail me at a.b@x.com or +91 9876543210, card 4111 1111 1111 1111, PAN ABCDE1234F, key sk-abcdefghijklmnopqrstuv")
    assert "[EMAIL]" in t and "[PHONE]" in t and "[CARD]" in t and "[PAN]" in t and "[SECRET]" in t
    assert c["EMAIL"] == 1
    t2, _ = mask_text("order id 1234 5678 9012 3456")  # fails Luhn -> not a card
    assert "[CARD]" not in t2
    msgs, cnt = mask_messages([{"role": "user", "content": "x@y.io"}, {"role": "user", "content": [{"type": "text", "text": "x@y.io"}]}])
    assert msgs[0]["content"] == "[EMAIL]" and msgs[1]["content"][0]["text"] == "[EMAIL]" and cnt["EMAIL"] == 2


def test_breaker_lifecycle():
    now = [0.0]
    b = CircuitBreaker(3, 30, 10, clock=lambda: now[0])
    for _ in range(3):
        assert b.allow()
        b.failure()
    assert b.state == "open" and not b.allow()
    now[0] = 11
    assert b.allow() and b.state == "half_open"
    assert not b.allow()  # only one probe
    b.failure()
    assert b.state == "open"
    now[0] = 25
    assert b.allow()
    b.success()
    assert b.state == "closed"


def test_breaker_release_does_not_wedge_half_open():
    now = [0.0]
    b = CircuitBreaker(1, 30, 1, clock=lambda: now[0])
    b.allow()
    b.failure()
    now[0] = 2
    assert b.allow()
    b.release()  # probe cancelled (lost hedge race)
    assert b.allow()


def test_retry_budget_caps_retries():
    now = [0.0]
    rb = RetryBudget(0.2, floor=1, clock=lambda: now[0])
    for _ in range(10):
        rb.note_request()
    n = 0
    while rb.can_retry():
        rb.note_retry()
        n += 1
    assert n == 3  # 0.2*10 + 1
    now[0] = 61
    assert rb.can_retry()


def test_latency_pct():
    s = LatencyStats()
    for i in range(100):
        s.add(i)
    assert s.pct(0.5) == 50 and s.pct(0.95) == 95


def test_db_url_normalisation():
    u = normalize_db_url("postgresql://u:p@ep-x.neon.tech/db?sslmode=require&channel_binding=require")
    assert u == "postgresql+asyncpg://u:p@ep-x.neon.tech/db?ssl=require"
    assert normalize_db_url("postgres://u@h/d").startswith("postgresql+asyncpg://")
    assert normalize_db_url("sqlite+aiosqlite:///x.db") == "sqlite+aiosqlite:///x.db"


def test_cacheability_and_semantic_text():
    ok = {"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}
    assert is_cacheable(ok, 0.3, True)
    assert not is_cacheable({**ok, "temperature": 0.9}, 0.3, True)
    assert not is_cacheable({**ok, "functions": []}, 0.3, True)  # legacy function-calling still bypasses the cache
    assert is_cacheable({**ok, "tools": [{"type": "function"}]}, 0.3, True)  # tool requests: exact cache only
    assert not is_cacheable({"messages": ok["messages"]}, 0.3, False)
    assert semantic_text(ok, 1) == "hi"
    assert semantic_text({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}, 1) is None


async def test_semantic_cache_partition_isolation_and_ttl():
    sc = SemanticCache(HashEmbedder(), 0.8, ttl_s=1, max_entries=100)
    r = await sc.lookup("p1", "what is the capital of france")
    await sc.add("p1", r.embedding, "what is the capital of france", {"v": 1})
    assert (await sc.lookup("p1", "what is the capital of france?")).entry == {"v": 1}
    assert (await sc.lookup("p2", "what is the capital of france")).entry is None  # other tenant/route
    assert (await sc.lookup("p1", "what is the capital of germany")).entry is None  # guard
    time.sleep(1.1)
    assert (await sc.lookup("p1", "what is the capital of france")).entry is None  # expired


async def test_semantic_cache_eviction_bound():
    sc = SemanticCache(HashEmbedder(), 0.9, ttl_s=100, max_entries=5)
    for i in range(20):
        r = await sc.lookup("p", f"unique question number {i} about topic {i*7}")
        await sc.add("p", r.embedding, f"q{i}", {"i": i})
    assert len(sc) == 5


def test_yaml_env_expansion(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig

    f = tmp_path / "c.yaml"
    f.write_text('providers: [{name: a, base_url: "${X_URL:-http://d}/v1"}]\nroutes: [{name: r, targets: [{provider: a, model: m}]}]')
    assert GatewayConfig.load(f).providers[0].base_url == "http://d/v1"
    monkeypatch.setenv("X_URL", "http://real")
    assert GatewayConfig.load(f).providers[0].base_url == "http://real/v1"


def test_embedder_falls_back_when_fastembed_missing():
    from gateway.embedder import make_embedder

    assert make_embedder("fastembed", "does/not-exist").name in ("hash", "fastembed")


def test_guard_number_words():
    assert not lexical_guard("List five fruits", "List ten fruits")
    assert lexical_guard("List three benefits of exercise", "Give me 3 benefits of exercise")
    assert lexical_guard("Which one is better, tea or coffee?", "Which is better, tea or coffee?")
    assert not lexical_guard("What is 1,000 plus 5?", "What is 1,000 plus 6?")
    assert lexical_guard("What is 1,000 plus 5?", "what is 1000 plus 5")


def test_upstream_error_message_unwrapped_from_list():
    import pytest as _pt

    from gateway.providers import UpstreamError, _raise_for_status

    raw = b'[{"error": {"code": 404, "message": "model retired", "status": "NOT_FOUND"}}]'
    with _pt.raises(UpstreamError) as ei:
        _raise_for_status(404, raw, "gemini")
    assert "model retired" in str(ei.value) and ei.value.kind == "client"

"""FastAPI app: OpenAI-compatible /v1/chat/completions with auth, limits, guardrails, 2-layer cache, routing,
cost accounting, metrics and a public demo/dashboard."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from . import __version__
from .cache import ExactCache, SemanticCache, exact_key, is_cacheable, semantic_partition, semantic_text
from .complexity import classify
from .config import GatewayConfig, RouteCfg, Settings, TargetCfg, normalize_db_url
from .db import Database, hash_key
from .embedder import make_embedder
from .guardrails import mask_messages
from .metrics import LiveStats, Metrics
from .providers import ProviderClient
from .router import AllUpstreamsFailed, ClientRequestError, Router
from .store import make_store
from .telemetry import finish_span, setup_tracing, start_span
from .usage import UsageRecorder

log = logging.getLogger("gateway")


def _peak_rss_mb():
    try:
        import resource  # Unix only

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:  # Windows
        return None
STATIC = Path(__file__).parent / "static"


class GatewayError(Exception):
    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code: str | None = None,
                 headers: dict[str, str] | None = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.headers = status, message, type_, code, headers or {}


@dataclass
class KeyCtx:
    id: int | None
    name: str
    tenant: str
    rpm: int
    daily_tokens: int
    daily_usd: float

    @property
    def bucket(self) -> str:
        return f"k{self.id}" if self.id else f"t:{self.tenant}"


@dataclass
class RC:  # per-request context
    ctx: KeyCtx
    route: RouteCfg
    rid: str
    t0: float
    span: Any
    stream: bool


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _messages_text(msgs: list[dict]) -> str:
    return "\n".join(m.get("content", "") if isinstance(m.get("content"), str) else json.dumps(m.get("content")) for m in msgs)


def _target_cost(t: TargetCfg | None, p: int, c: int) -> float:
    return 0.0 if t is None else (p * t.price_in + c * t.price_out) / 1_000_000


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, separators=(',', ':'))}\n\n"


class Gateway:
    def __init__(self, settings: Settings, cfg: GatewayConfig, clients: dict[str, httpx.AsyncClient] | None = None, store=None):
        self.settings, self.cfg = settings, cfg
        self.metrics, self.stats = Metrics(), LiveStats()
        self.store = store or make_store(settings.redis_url, cfg.cache.exact_max_entries * 4)
        self.db = Database(normalize_db_url(settings.database_url))
        self.providers = {p.name: ProviderClient(p, client=(clients or {}).get(p.name)) for p in cfg.providers}
        self.router = Router(cfg, self.providers, self.metrics)
        cc = cfg.cache
        self.exact = ExactCache(self.store, cc.exact_ttl_s) if cc.enabled else None
        self.sem: SemanticCache | None = None
        if cc.enabled and cc.semantic_enabled:
            self.sem = SemanticCache(make_embedder(cc.embedder, cc.embedder_model), cc.semantic_threshold,
                                     cc.semantic_ttl_s, cc.semantic_max_entries, cc.semantic_guard)
        self.recorder = UsageRecorder(self.db, self.stats, settings.usage_flush_interval_s)
        self.router.embedder = self.sem.embedder if self.sem is not None else None
        self.inflight: dict[str, asyncio.Future] = {}
        self._auth_cache: dict[str, tuple[KeyCtx, float]] = {}
        self._db_task: asyncio.Task | None = None
        self.persist = bool(settings.cache_persist and self.exact is not None)
        self._persist_q: list[dict] = []
        self._persist_task: asyncio.Task | None = None
        self._last_purge = 0.0

    # ------------------------------------------------------------------ lifecycle
    async def startup(self) -> None:
        try:
            await asyncio.wait_for(self.db.init(), timeout=20)
            await self._restore_budgets()
            await self._warm_cache()
        except Exception as e:  # noqa: BLE001
            log.warning("database init failed (%s); running degraded, will retry", e)
            self._db_task = asyncio.create_task(self._db_retry())
        self.recorder.start()
        if self.sem is not None:  # warm the embedder so the first visitor after a restart does not pay for it
            try:
                for _ in range(2):
                    await self.sem.embedder.embed("warm up the similarity check")
            except Exception as e:  # noqa: BLE001
                log.warning("embedder warm-up failed: %s", e)
        if self.persist:
            self._persist_task = asyncio.create_task(self._persist_loop())

    async def _restore_budgets(self) -> None:
        """Rebuild today's budget counters from the usage log so a restart cannot reset daily limits.
        (Usage is flushed every few seconds, so a hard crash can lose at most one flush interval.)"""
        try:
            rows = await self.db.today_billed_usage()
            day = time.strftime("%Y%m%d", time.gmtime())
            for key_id, tenant, tokens, cost in rows:
                bucket = f"k{key_id}" if key_id else f"t:{tenant}"
                for suffix, value in (("tok", int(tokens or 0)), ("usd", int((cost or 0) * 1e6))):
                    k = f"bud:{bucket}:{day}:{suffix}"
                    if value > int(await self.store.get(k) or 0):  # never lower a counter another instance already advanced
                        await self.store.set(k, value, ttl=90000)
            if rows:
                log.info("restored budget counters for %d bucket(s) from the usage log", len(rows))
        except Exception as e:  # noqa: BLE001
            log.warning("budget restore failed: %s", e)

    # ------------------------------------------------------------------ opt-in cache persistence
    async def _warm_cache(self) -> None:
        """Reload unexpired cache entries from Postgres so a restart/redeploy does not start cold."""
        if not self.persist:
            return
        try:
            cc, now = self.cfg.cache, time.time()
            n_exact = n_sem = 0
            for r in reversed(await self.db.load_cache_entries(cc.semantic_max_entries)):  # oldest first: newest survive eviction
                exact_ttl = r.created_ts + cc.exact_ttl_s - now
                if exact_ttl > 0:
                    await self.store.set(r.ekey, r.entry, ttl=exact_ttl)
                    n_exact += 1
                sem_exp = r.created_ts + cc.semantic_ttl_s
                if (self.sem is not None and r.embedding and r.partition and r.prompt_text and sem_exp > now
                        and r.embedder == self.sem.embedder.name):
                    emb = np.frombuffer(r.embedding, dtype=np.float32)
                    if emb.shape[0] == self.sem.embedder.dim:  # skip rows written by a different embedder
                        await self.sem.add(r.partition, emb.copy(), r.prompt_text, r.entry, created=r.created_ts, expires=sem_exp)
                        n_sem += 1
            log.info("cache warm-start: %d exact, %d semantic entries restored", n_exact, n_sem)
        except Exception as e:  # noqa: BLE001
            log.warning("cache warm-start failed: %s", e)

    async def _flush_cache(self) -> None:
        while self._persist_q:
            batch, self._persist_q = self._persist_q[:500], self._persist_q[500:]
            try:
                await self.db.insert_cache_entries(batch)
                if time.time() - self._last_purge > 3600:
                    self._last_purge = time.time()
                    await self.db.purge_expired_cache()
            except Exception as e:  # noqa: BLE001
                log.warning("cache persist failed, dropped %d entries: %s", len(batch), e)

    async def _persist_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.usage_flush_interval_s)
            await self._flush_cache()

    async def purge_cache(self) -> dict:
        """Forget everything: persisted rows, exact entries and the semantic index."""
        n_db = 0
        try:
            n_db = await self.db.purge_cache()
        except Exception as e:  # noqa: BLE001
            log.warning("cache purge (db) failed: %s", e)
        self._persist_q.clear()
        return {"db_rows_deleted": n_db, "exact_entries_cleared": await self.store.clear_prefix("ec:"),
                "semantic_entries_cleared": self.sem.clear() if self.sem is not None else 0}

    async def _db_retry(self) -> None:
        delay = 3.0
        while not self.db.ok:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
            try:
                await asyncio.wait_for(self.db.init(), timeout=20)
                log.info("database connected")
                await self._restore_budgets()
                await self._warm_cache()
            except Exception as e:  # noqa: BLE001
                log.warning("database retry failed: %s", e)

    async def shutdown(self) -> None:
        if self._db_task:
            self._db_task.cancel()
        if self._persist_task:
            self._persist_task.cancel()
            await asyncio.gather(self._persist_task, return_exceptions=True)
        await self._flush_cache()
        await self.recorder.stop()
        for p in self.providers.values():
            await p.aclose()
        await self.store.close()
        await self.db.dispose()

    # ------------------------------------------------------------------ auth & limits
    async def authenticate(self, header: str | None) -> KeyCtx:
        lim = self.cfg.limits
        if not header or not header.lower().startswith("bearer "):
            raise GatewayError(401, "Missing API key. Send 'Authorization: Bearer <key>'.", "authentication_error", "missing_api_key")
        token = header[7:].strip()
        bk = self.settings.bootstrap_key
        if bk and hmac.compare_digest(token, bk):  # works even when the DB is down
            return KeyCtx(None, "bootstrap", "bootstrap", lim.default_rpm * 4, lim.default_daily_tokens * 5, lim.default_daily_usd * 5)
        h = hash_key(token)
        hit = self._auth_cache.get(h)
        if hit and hit[1] > time.time():
            return hit[0]
        try:
            row = await self.db.find_key(h)
        except Exception as e:  # noqa: BLE001
            log.warning("auth lookup failed: %s", e)
            raise GatewayError(503, "Auth backend unavailable, retry shortly.", "service_unavailable", "auth_unavailable") from e
        if row is None or not row.active:
            raise GatewayError(401, "Invalid API key.", "authentication_error", "invalid_api_key")
        ctx = KeyCtx(row.id, row.name, row.tenant, row.rpm, row.daily_tokens, row.daily_usd)
        self._auth_cache[h] = (ctx, time.time() + 60)
        return ctx

    def admin_ok(self, request: Request) -> bool:
        k = self.settings.admin_key
        auth = request.headers.get("authorization", "")
        return bool(k) and auth.lower().startswith("bearer ") and hmac.compare_digest(auth[7:].strip(), k)

    async def _window_ok(self, bucket: str, limit: float) -> tuple[bool, int]:
        now = time.time()
        w, frac = int(now // 60), (now % 60) / 60
        cur = await self.store.incr(f"rl:{bucket}:{w}", 1, ttl=130)
        prev = int(await self.store.get(f"rl:{bucket}:{w - 1}") or 0)
        return (prev * (1 - frac) + cur) <= limit, int(60 - now % 60) + 1

    async def _enforce(self, ctx: KeyCtx) -> None:
        ok, retry = await self._window_ok(ctx.bucket, ctx.rpm)
        if not ok:
            self.metrics.limited.labels("rpm").inc()
            raise GatewayError(429, f"Rate limit exceeded ({ctx.rpm} requests/min).", "rate_limit_error", "rate_limit_exceeded", {"Retry-After": str(retry)})
        day = time.strftime("%Y%m%d", time.gmtime())
        toks = int(await self.store.get(f"bud:{ctx.bucket}:{day}:tok") or 0)
        micro = int(await self.store.get(f"bud:{ctx.bucket}:{day}:usd") or 0)
        if toks >= ctx.daily_tokens or micro >= ctx.daily_usd * 1e6:
            self.metrics.limited.labels("budget").inc()
            raise GatewayError(429, "Daily token/cost budget exhausted.", "rate_limit_error", "budget_exceeded", {"Retry-After": "3600"})

    async def demo_limits(self, ip: str) -> None:
        lim, h = self.cfg.limits, hashlib.sha1(ip.encode()).hexdigest()[:12]
        ok, retry = await self._window_ok(f"demo-ip:{h}", lim.demo_ip_rpm)
        day = time.strftime("%Y%m%d", time.gmtime())
        n = await self.store.incr(f"dd:{h}:{day}", 1, ttl=90000)
        if not ok or n > lim.demo_ip_daily:
            self.metrics.limited.labels("demo_ip").inc()
            raise GatewayError(429, "Demo limit reached for your IP. Try again later or deploy your own copy!", "rate_limit_error", "demo_limit", {"Retry-After": str(retry)})

    # ------------------------------------------------------------------ request preparation
    def _prepare(self, body: dict) -> dict:
        lim = self.cfg.limits
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(isinstance(m, dict) and "role" in m for m in msgs):
            raise GatewayError(400, "'messages' must be a non-empty list of {role, content} objects.", code="invalid_messages")
        req = {k: v for k, v in body.items() if k not in ("model", "stream", "stream_options")}
        try:
            if req.get("max_completion_tokens") is not None:
                req["max_completion_tokens"] = min(int(req["max_completion_tokens"]), lim.max_tokens_cap)
            else:
                req["max_tokens"] = min(int(req.get("max_tokens") or lim.max_tokens_cap), lim.max_tokens_cap)
        except (TypeError, ValueError) as e:
            raise GatewayError(400, "max_tokens must be an integer.", code="invalid_max_tokens") from e
        if self.cfg.guardrails.pii_mask:
            req["messages"], counts = mask_messages(msgs)
            for k, v in counts.items():
                self.metrics.pii.labels(k).inc(v)
        return req

    @staticmethod
    def _fits(entry: dict, req: dict) -> bool:
        cap = req.get("max_completion_tokens") or req.get("max_tokens")
        return not cap or entry["usage"]["completion_tokens"] <= cap

    # ------------------------------------------------------------------ accounting
    async def _account(self, rc: RC, *, status: int, layer: str, provider: str | None = None, model: str | None = None,
                       usage: tuple[int, int] = (0, 0), cost: float = 0.0, avoided: float = 0.0, saved_tokens: int = 0,
                       upstream_ms: float = 0.0, fallbacks: int = 0, hedged: bool = False, error: str | None = None,
                       overhead_ms: float | None = None, clean: bool = True) -> float:
        latency = (time.perf_counter() - rc.t0) * 1000
        p, c = usage
        overhead = max(0.0, latency - upstream_ms) if overhead_ms is None else overhead_ms
        m, rn = self.metrics, rc.route.name
        m.requests.labels(rn, str(status), layer, str(rc.stream).lower()).inc()
        if status < 400:
            m.duration.labels(rn, layer).observe(latency / 1000)
            if clean:  # failovers, hedge waits and cascade retries are not gateway work
                m.overhead.labels(layer).observe(overhead / 1000)
            m.tokens.labels(rn, "prompt").inc(p)
            m.tokens.labels(rn, "completion").inc(c)
            if saved_tokens:
                m.tokens.labels(rn, "saved").inc(saved_tokens)
            m.cost.labels(rn).inc(cost)
            if avoided:
                m.avoided.labels(rn, layer).inc(avoided)
        if status < 400 and layer == "miss":
            day = time.strftime("%Y%m%d", time.gmtime())
            await self.store.incr(f"bud:{rc.ctx.bucket}:{day}:tok", p + c, ttl=90000)
            await self.store.incr(f"bud:{rc.ctx.bucket}:{day}:usd", int(cost * 1e6), ttl=90000)
        self.recorder.record(dict(
            request_id=rc.rid, key_id=rc.ctx.id, tenant=rc.ctx.tenant, route=rn, model=model, provider=provider,
            cache_layer=layer, status=status, stream=rc.stream, prompt_tokens=p, completion_tokens=c, cost_usd=cost,
            avoided_usd=avoided, latency_ms=latency, upstream_ms=upstream_ms, overhead_ms=overhead, clean=clean, fallbacks=fallbacks,
            hedged=hedged, error=(error or None) and error[:300]))
        finish_span(rc.span, **{"gen_ai.provider.name": provider, "gen_ai.response.model": model,
                                "gen_ai.usage.input_tokens": p, "gen_ai.usage.output_tokens": c,
                                "gateway.cache.layer": layer, "http.response.status_code": status,
                                "gateway.cost_usd": cost, "gateway.fallbacks": fallbacks})
        return latency

    @staticmethod
    def _headers(rc: RC, layer: str, *, provider=None, model=None, sim=None, latency=None, cost=None, fallbacks=0, hedged=False) -> dict:
        h = {"x-request-id": rc.rid, "x-gateway-route": rc.route.name, "x-gateway-cache": layer}
        if provider:
            h["x-gateway-provider"], h["x-gateway-model"] = provider, model or ""
        if sim is not None:
            h["x-gateway-similarity"] = f"{sim:.4f}"
        if latency is not None:
            h["x-gateway-latency-ms"] = f"{latency:.1f}"
        if cost is not None:
            h["x-gateway-cost-usd"] = f"{cost:.8f}"
        if fallbacks:
            h["x-gateway-fallbacks"] = str(fallbacks)
        if hedged:
            h["x-gateway-hedged"] = "1"
        return h

    async def _upstream_failure(self, rc: RC, e: Exception) -> GatewayError:
        if isinstance(e, ClientRequestError):
            await self._account(rc, status=e.status, layer="miss", error=str(e))
            return GatewayError(e.status, f"Upstream rejected the request: {e}", "invalid_request_error", "upstream_rejected")
        assert isinstance(e, AllUpstreamsFailed)
        status = 503 if e.all_circuit else 502
        await self._account(rc, status=status, layer="miss", error=str(e))
        return GatewayError(status, "All upstream providers failed or are unavailable. Please retry.", "upstream_error", "all_providers_failed", {"Retry-After": "5"})

    # ------------------------------------------------------------------ main pipeline
    async def chat(self, ctx: KeyCtx, body: dict, *, bypass_cache: bool = False) -> Response:
        t0 = time.perf_counter()
        rid = "req_" + uuid.uuid4().hex[:16]
        route = self.router.routes.get(body.get("model"))
        if route is None:
            raise GatewayError(404, f"Model '{body.get('model')}' not found. Available: {sorted(self.router.routes)}", code="model_not_found")
        req = self._prepare(body)
        stream = bool(body.get("stream"))
        wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        # Cascade / adaptive-simple answers must be validated before any token reaches the client, so for
        # stream=true we run them to completion internally and replay the validated answer as SSE.
        buffered = stream and "tools" not in req and (route.strategy == "cascade" or (
            route.strategy == "adaptive" and classify(req, route.adaptive_max_chars, route.adaptive_keywords)[0] == "simple"))
        await self._enforce(ctx)
        span = start_span("gateway.chat", **{"gen_ai.operation.name": "chat", "gen_ai.request.model": route.name,
                                             "gateway.request_id": rid, "gateway.tenant": ctx.tenant, "gateway.stream": stream})
        rc = RC(ctx, route, rid, t0, span, stream)
        cc = self.cfg.cache
        cacheable = bool(self.exact is not None and route.cache and not bypass_cache
                         and not (stream and "tools" in req)  # tool-call deltas are not replayable: bypass for streams
                         and is_cacheable(req, cc.max_temperature, cc.cache_when_temperature_unset))
        ekey = exact_key(ctx.tenant, route.name, req) if cacheable else None
        sem_part = sem_text = sem_emb = None
        sim: float | None = None

        if cacheable:
            entry = await self.exact.get(ekey)
            if entry and self._fits(entry, req):
                self.metrics.cache_events.labels("exact", "hit").inc()
                return await self._serve_cached(rc, entry, "exact", None, wants_usage)
            self.metrics.cache_events.labels("exact", "miss").inc()
            if self.sem is not None:
                sem_text = semantic_text(req, cc.semantic_max_user_turns)
                if sem_text:
                    try:
                        sem_part = semantic_partition(ctx.tenant, route.name, req)
                        t_emb = time.perf_counter()
                        r = await self.sem.lookup(sem_part, sem_text)
                        emb_ms = (time.perf_counter() - t_emb) * 1000
                        self.metrics.embed.observe(emb_ms / 1000)
                        self.stats.record_embed(emb_ms)
                        sem_emb, sim = r.embedding, r.similarity
                        if r.entry and self._fits(r.entry, req):
                            self.metrics.cache_events.labels("semantic", "hit").inc()
                            self.metrics.similarity.labels("hit").observe(sim or 0)
                            return await self._serve_cached(rc, r.entry, "semantic", sim, wants_usage)
                        self.metrics.cache_events.labels("semantic", "guard_reject" if r.guard_rejected else "miss").inc()
                        if sim is not None:
                            self.metrics.similarity.labels("miss").observe(max(0.0, sim))
                    except Exception as e:  # noqa: BLE001  fail open: a broken embedder must not break serving
                        log.warning("semantic cache lookup failed: %s", e)
                        sem_part = sem_emb = None
                else:  # multi-turn, tools, multimodal, or non-Latin script: exact cache only
                    self.metrics.cache_events.labels("semantic", "skip").inc()

        if stream and not buffered:
            try:
                res = await self.router.open_stream(route, req)
            except (AllUpstreamsFailed, ClientRequestError) as e:
                raise await self._upstream_failure(rc, e) from e
            hdr = self._headers(rc, "miss", provider=res.target.provider, model=res.target.model, sim=sim,
                                fallbacks=res.fallbacks, hedged=res.hedged)
            gen = self._stream_gen(rc, res, cacheable, ekey, sem_part, sem_text, sem_emb, wants_usage, req)
            return StreamingResponse(gen, media_type="text/event-stream", headers={**hdr, "cache-control": "no-cache"})

        # ---- non-streaming miss, with singleflight (identical in-flight requests share one upstream call)
        layer, leader, fut = "miss", True, None
        if cacheable and ekey in self.inflight:
            leader, layer = False, "coalesced"
            self.metrics.coalesced.inc()
            try:
                res = await asyncio.shield(self.inflight[ekey])
            except (AllUpstreamsFailed, ClientRequestError) as e:
                raise await self._upstream_failure(rc, e) from e
        else:
            if cacheable:
                fut = asyncio.get_running_loop().create_future()
                fut.add_done_callback(lambda f: f.cancelled() or f.exception())  # mark retrieved
                self.inflight[ekey] = fut
            try:
                res = await self.router.complete(route, req)
                if fut and not fut.done():
                    fut.set_result(res)
            except (AllUpstreamsFailed, ClientRequestError) as e:
                if fut and not fut.done():
                    fut.set_exception(e)
                raise await self._upstream_failure(rc, e) from e
            except asyncio.CancelledError:
                if fut and not fut.done():
                    fut.set_exception(AllUpstreamsFailed([]))
                raise
            finally:
                if fut:
                    self.inflight.pop(ekey, None)

        data = copy.deepcopy(res.data)
        u = data.get("usage") or {}
        content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        p = int(u.get("prompt_tokens") or _est_tokens(_messages_text(req["messages"])))
        c = int(u.get("completion_tokens") or _est_tokens(content))
        wp, wc = sum(w[1] for w in res.wasted), sum(w[2] for w in res.wasted)  # rejected cascade answers + verification samples
        full_cost = _target_cost(res.target, p, c) + sum(_target_cost(w[0], w[1], w[2]) for w in res.wasted)
        msg = data["choices"][0].get("message") or {}
        finish = data["choices"][0].get("finish_reason")
        storable = (finish == "stop" and content.strip()) or (finish == "tool_calls" and msg.get("tool_calls"))
        if leader and cacheable and storable:
            await self._store_cache(rc, ekey, sem_part, sem_text, sem_emb, data, p, c, full_cost, res.target)
        latency = await self._account(
            rc, status=200, layer=layer, provider=res.target.provider, model=res.target.model, usage=(p + wp, c + wc) if leader else (0, 0),
            cost=full_cost if leader else 0.0, avoided=0.0 if leader else full_cost, saved_tokens=0 if leader else p + c + wp + wc,
            upstream_ms=res.upstream_ms if leader else 0.0, fallbacks=res.fallbacks, hedged=res.hedged,
            clean=not (res.fallbacks or res.hedged or res.escalations))
        hdr = self._headers(rc, layer, provider=res.target.provider, model=res.target.model, sim=sim, latency=latency,
                            cost=full_cost if leader else 0.0, fallbacks=res.fallbacks, hedged=res.hedged)
        if buffered:
            data.setdefault("id", "chatcmpl-" + uuid.uuid4().hex[:24])
            data.setdefault("created", int(time.time()))
            return StreamingResponse(self._replay(data, wants_usage), media_type="text/event-stream",
                                     headers={**hdr, "x-gateway-buffered-stream": "1", "cache-control": "no-cache"})
        return JSONResponse(data, headers=hdr)

    async def _store_cache(self, rc, ekey, sem_part, sem_text, sem_emb, data, p, c, cost, target) -> None:
        entry = {"response": data, "usage": {"prompt_tokens": p, "completion_tokens": c}, "cost_usd": cost,
                 "provider": target.provider, "model": target.model, "created": time.time()}
        await self.exact.put(ekey, entry)
        use_sem = self.sem is not None and sem_part and sem_emb is not None and sem_text
        if use_sem:
            await self.sem.add(sem_part, sem_emb, sem_text, entry)
        if self.persist and len(self._persist_q) < 5000:
            cc = self.cfg.cache
            self._persist_q.append(dict(
                ekey=ekey, tenant=rc.ctx.tenant, route=rc.route.name, partition=sem_part if use_sem else None,
                prompt_text=sem_text if use_sem else None, embedder=self.sem.embedder.name if use_sem else None,
                embedding=np.asarray(sem_emb, dtype=np.float32).tobytes() if use_sem else None, entry=entry,
                created_ts=entry["created"], expires_ts=entry["created"] + max(cc.exact_ttl_s, cc.semantic_ttl_s)))

    async def _serve_cached(self, rc: RC, entry: dict, layer: str, sim: float | None, wants_usage: bool) -> Response:
        resp = copy.deepcopy(entry["response"])
        resp["id"], resp["created"] = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        saved = entry["usage"]["prompt_tokens"] + entry["usage"]["completion_tokens"]
        latency = await self._account(rc, status=200, layer=layer, provider=entry.get("provider"), model=entry.get("model"),
                                      avoided=entry["cost_usd"], saved_tokens=saved, overhead_ms=None)
        hdr = self._headers(rc, layer, provider=entry.get("provider"), model=entry.get("model"), sim=sim, latency=latency, cost=0.0)
        if rc.stream:
            return StreamingResponse(self._replay(resp, wants_usage), media_type="text/event-stream", headers={**hdr, "cache-control": "no-cache"})
        return JSONResponse(resp, headers=hdr)

    @staticmethod
    async def _replay(resp: dict, wants_usage: bool):
        content = (resp["choices"][0]["message"].get("content")) or ""
        base = {"id": resp["id"], "object": "chat.completion.chunk", "created": resp["created"], "model": resp.get("model")}

        def chunk(delta, fr=None):
            return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": fr}]})

        yield chunk({"role": "assistant", "content": ""})
        pieces = re.findall(r"\S+\s*", content)
        for i in range(0, len(pieces), 3):
            yield chunk({"content": "".join(pieces[i : i + 3])})
            await asyncio.sleep(0)
        yield chunk({}, "stop")
        if wants_usage:
            yield _sse({**base, "choices": [], "usage": resp.get("usage")})
        yield "data: [DONE]\n\n"

    async def _stream_gen(self, rc: RC, res, cacheable, ekey, sem_part, sem_text, sem_emb, wants_usage, req):
        parts: list[str] = []
        usage: dict | None = None
        finish = None
        completed, error, first = False, None, True
        first_ms = 0.0
        try:
            async for line in res.handle.iterate():
                payload = line[5:].strip()
                if payload == "[DONE]":
                    completed = True
                    yield "data: [DONE]\n\n"
                    break
                null_usage = '"usage":null' in payload or '"usage": null' in payload
                skip = False
                if cacheable or not null_usage:
                    try:
                        obj = json.loads(payload)
                        if obj.get("usage"):
                            usage = obj["usage"]
                            if not obj.get("choices") and not wants_usage:
                                skip = True
                        for ch in obj.get("choices") or []:
                            d = (ch.get("delta") or {}).get("content")
                            if d:
                                parts.append(d)
                            finish = ch.get("finish_reason") or finish
                    except ValueError:
                        pass
                if skip:
                    continue
                if first:
                    first, first_ms = False, (time.perf_counter() - rc.t0) * 1000
                yield line + "\n\n"
            if not completed:
                error = "upstream stream ended without [DONE]"
                yield _sse({"error": {"message": error, "type": "upstream_error"}})
                yield "data: [DONE]\n\n"
        except GeneratorExit:
            error = "client disconnected"
            raise
        except Exception as e:  # noqa: BLE001  mid-stream upstream failure
            error = f"{type(e).__name__}: {e}"
            yield _sse({"error": {"message": "upstream stream failed", "type": "upstream_error"}})
            yield "data: [DONE]\n\n"
        finally:
            await res.handle.close()
            text = "".join(parts)
            p = int((usage or {}).get("prompt_tokens") or _est_tokens(_messages_text(req["messages"])))
            c = int((usage or {}).get("completion_tokens") or _est_tokens(text))
            cost = _target_cost(res.target, p, c)
            ok = completed and error is None
            if ok and cacheable and finish == "stop" and text.strip():
                try:
                    data = {"id": "chatcmpl-" + uuid.uuid4().hex[:24], "object": "chat.completion", "created": int(time.time()),
                            "model": res.target.model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}}
                    await self._store_cache(rc, ekey, sem_part, sem_text, sem_emb, data, p, c, cost, res.target)
                except Exception as e:  # noqa: BLE001
                    log.warning("stream cache store failed: %s", e)
            status = 200 if ok else (499 if error == "client disconnected" else 502)
            await self._account(rc, status=status, layer="miss", provider=res.target.provider, model=res.target.model,
                                usage=(p, c), cost=cost, upstream_ms=res.upstream_ms, fallbacks=res.fallbacks, hedged=res.hedged,
                                error=error, overhead_ms=max(0.0, first_ms - res.upstream_ms) if first_ms else 0.0,
                                clean=not (res.fallbacks or res.hedged))

    # ------------------------------------------------------------------ views
    def providers_view(self) -> dict:
        out = {}
        for n, p in self.providers.items():
            if p.cfg.hidden:
                continue
            tot, tt = self.router.lat_total[n], self.router.lat_ttft[n]
            out[n] = {"configured": p.configured, "breaker": self.router.breakers[n].state,
                      "p50_ms": tot.pct(0.5) and round(tot.pct(0.5), 1), "p95_ms": tot.pct(0.95) and round(tot.pct(0.95), 1),
                      "ttft_p50_ms": tt.pct(0.5) and round(tt.pct(0.5), 1), "samples": len(tot) + len(tt),
                      "rate_limited": [{"model": m, "retry_in_s": int(b.retry_in()), "retry_after_s": b.last_retry_after}
                                       for (pn, m), b in self.router.model_breakers.items() if pn == n and b.retry_in() > 0]}
        return out

    def routes_view(self) -> list[dict]:
        return [{"name": r.name, "strategy": r.strategy, "description": r.description,
                 "targets": [f"{t.provider}/{t.model}" for t in self.router.targets_for(r)],
                 "fallback": [f"{t.provider}/{t.model}" for t in self.router._fallback_targets(r)]} for r in self.cfg.routes if not r.hidden]


async def _read_json(request: Request, max_bytes: int) -> dict:
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > max_bytes:
        raise GatewayError(413, f"Request body too large (max {max_bytes} bytes).", code="body_too_large")
    raw = await request.body()
    if len(raw) > max_bytes:
        raise GatewayError(413, f"Request body too large (max {max_bytes} bytes).", code="body_too_large")
    try:
        obj = json.loads(raw)
    except ValueError as e:
        raise GatewayError(400, "Body must be valid JSON.", code="invalid_json") from e
    if not isinstance(obj, dict):
        raise GatewayError(400, "Body must be a JSON object.", code="invalid_json")
    return obj


def create_app(settings: Settings | None = None, cfg: GatewayConfig | None = None,
               clients: dict[str, httpx.AsyncClient] | None = None, store=None) -> FastAPI:
    settings = settings or Settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # per-request INFO logs cost real CPU under load
    cfg = cfg or GatewayConfig.load(settings.config_path)
    if settings.embedder:
        cfg.cache.embedder = settings.embedder  # type: ignore[assignment]
    gw = Gateway(settings, cfg, clients, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_tracing()
        await gw.startup()
        yield
        await gw.shutdown()

    app = FastAPI(title="LLM Gateway", version=__version__, lifespan=lifespan, docs_url="/docs", redoc_url=None)
    app.state.gw = gw

    @app.exception_handler(GatewayError)
    async def _gw_err(_: Request, exc: GatewayError):
        return JSONResponse({"error": {"message": exc.message, "type": exc.type, "code": exc.code}}, status_code=exc.status, headers=exc.headers)

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        log.exception("unhandled error: %s", exc)
        return JSONResponse({"error": {"message": "Internal gateway error.", "type": "server_error", "code": "internal_error"}}, status_code=500)

    # ---------------- OpenAI-compatible API
    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        ctx = await gw.authenticate(request.headers.get("authorization"))
        body = await _read_json(request, cfg.limits.max_body_bytes)
        bypass = request.headers.get("x-gateway-cache", "").lower() in ("bypass", "no-cache") or "no-cache" in request.headers.get("cache-control", "").lower()
        return await gw.chat(ctx, body, bypass_cache=bypass)

    @app.get("/v1/models")
    async def models(request: Request):
        await gw.authenticate(request.headers.get("authorization"))
        return {"object": "list", "data": [{"id": r.name, "object": "model", "owned_by": "gateway"} for r in cfg.routes if not r.hidden]}

    # ---------------- ops
    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "version": __version__}

    @app.get("/readyz")
    async def readyz():
        db_ok = await asyncio.wait_for(gw.db.ping(), timeout=5) if gw.db.ok else False
        return JSONResponse({"db": db_ok, "store": await gw.store.ping(), "store_kind": gw.store.kind,
                             "providers": {n: v["configured"] for n, v in gw.providers_view().items()}},
                            status_code=200 if (db_ok or True) else 503)

    @app.get("/metrics")
    async def metrics_ep(request: Request):
        t = settings.metrics_token
        if t and not hmac.compare_digest(request.headers.get("authorization", "")[7:].strip(), t):
            raise GatewayError(401, "metrics token required", "authentication_error")
        return Response(gw.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/public/stats")
    async def public_stats():
        cc = cfg.cache
        return {**gw.stats.snapshot(), "providers": gw.providers_view(), "routes": gw.routes_view(),
                "config": {"semantic_threshold": cc.semantic_threshold, "embedder": cc.embedder, "semantic_guard": cc.semantic_guard,
                           "store": gw.store.kind, "semantic_entries": len(gw.sem) if gw.sem is not None else 0,
                           "pii_mask": cfg.guardrails.pii_mask, "version": __version__, "cache_persist": gw.persist,
                           "embedder_active": gw.sem.embedder.name if gw.sem is not None else None,
                           "peak_rss_mb": _peak_rss_mb()}}

    # ---------------- public demo (strictly rate limited)
    @app.post("/demo/chat")
    async def demo_chat(request: Request):
        if not settings.demo_enabled:
            raise GatewayError(404, "Demo disabled.", code="demo_disabled")
        body = await _read_json(request, 4000)
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 500:
            raise GatewayError(400, "'prompt' must be a string of 1-500 characters.", code="invalid_prompt")
        ip = (request.headers.get("x-forwarded-for", "").split(",")[0].strip()) or (request.client.host if request.client else "unknown")
        await gw.demo_limits(ip)
        lim = cfg.limits
        ctx = KeyCtx(None, "demo", "demo", lim.demo_global_rpm, lim.demo_global_daily_tokens, 5.0)
        resp = await gw.chat(ctx, {"model": lim.demo_route, "temperature": 0.2, "max_tokens": lim.demo_max_tokens,
                                   "messages": [{"role": "user", "content": prompt.strip()}]}, bypass_cache=bool(body.get("bypass_cache")))
        data, h = json.loads(resp.body), resp.headers
        u = data.get("usage") or {}
        return {"answer": data["choices"][0]["message"]["content"], "cache": h.get("x-gateway-cache"),
                "similarity": h.get("x-gateway-similarity"), "latency_ms": h.get("x-gateway-latency-ms"),
                "provider": h.get("x-gateway-provider"), "model": h.get("x-gateway-model"), "route": h.get("x-gateway-route"),
                "tokens": {"prompt": u.get("prompt_tokens"), "completion": u.get("completion_tokens")},
                "cost_usd": h.get("x-gateway-cost-usd"), "fallbacks": h.get("x-gateway-fallbacks", "0"),
                "hedged": h.get("x-gateway-hedged") == "1", "request_id": h.get("x-request-id")}

    # ---------------- admin
    def _admin(request: Request) -> None:
        if not gw.admin_ok(request):
            raise GatewayError(401, "Admin key required.", "authentication_error", "admin_required")

    @app.post("/admin/keys")
    async def create_key(request: Request):
        _admin(request)
        b = await _read_json(request, 4000)
        name = str(b.get("name") or "").strip()
        if not name:
            raise GatewayError(400, "'name' is required.")
        key = "gw_" + secrets.token_urlsafe(24)
        lim = cfg.limits
        row = await gw.db.create_key(name=name, tenant=str(b.get("tenant") or name), key=key, rpm=int(b.get("rpm") or lim.default_rpm),
                                     daily_tokens=int(b.get("daily_tokens") or lim.default_daily_tokens),
                                     daily_usd=float(b.get("daily_usd") or lim.default_daily_usd))
        return {"id": row.id, "key": key, "name": row.name, "tenant": row.tenant, "rpm": row.rpm,
                "daily_tokens": row.daily_tokens, "daily_usd": row.daily_usd, "note": "Store this key now; it is not shown again."}

    @app.get("/admin/keys")
    async def list_keys(request: Request):
        _admin(request)
        return [{"id": k.id, "name": k.name, "tenant": k.tenant, "prefix": k.prefix, "rpm": k.rpm, "daily_tokens": k.daily_tokens,
                 "daily_usd": k.daily_usd, "active": k.active, "created_at": k.created_at.isoformat()} for k in await gw.db.list_keys()]

    @app.delete("/admin/keys/{key_id}")
    async def revoke_key(key_id: int, request: Request):
        _admin(request)
        ok = await gw.db.revoke_key(key_id)
        gw._auth_cache.clear()
        if not ok:
            raise GatewayError(404, "Key not found.", code="key_not_found")
        return {"revoked": key_id}

    @app.delete("/admin/cache")
    async def purge_cache(request: Request):
        _admin(request)
        return await gw.purge_cache()

    @app.get("/admin/usage")
    async def usage(request: Request, hours: int = 24):
        _admin(request)
        return await gw.db.usage_summary(min(max(hours, 1), 24 * 30))

    # ---------------- UI
    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    return app


def app_factory() -> FastAPI:  # for `uvicorn gateway.app:app_factory --factory`
    return create_app()

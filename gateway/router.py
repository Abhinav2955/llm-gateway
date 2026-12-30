"""Routing engine: fallback chains, hedged requests, cascade (cheap -> strong), circuit breakers, retry budget.

All strategies share one primitive, `_race`: launch target 0; if it fails (fallback) or is slower than `delay`
(hedge) launch the next target; first success wins, losers are cancelled and cleaned up.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass, field

from .breaker import CircuitBreaker, LatencyStats, RetryBudget
from .complexity import classify
from .config import GatewayConfig, RouteCfg, TargetCfg
from .metrics import Metrics
from .providers import ProviderClient, StreamHandle, UpstreamError
from .verify import answers_agree

log = logging.getLogger("gateway.router")


class AllUpstreamsFailed(Exception):
    def __init__(self, errors: list[UpstreamError]):
        self.errors = errors
        super().__init__("; ".join(f"{e.provider}:{e.kind}:{e}" for e in errors) or "no upstream available")

    @property
    def all_circuit(self) -> bool:
        return bool(self.errors) and all(e.kind in ("circuit", "budget") for e in self.errors)


class ClientRequestError(Exception):
    """Upstream rejected the request itself (4xx): retrying elsewhere will not help."""

    def __init__(self, status: int, message: str, body: dict | None):
        super().__init__(message)
        self.status, self.body = status, body


@dataclass
class AttemptState:
    used: int = 0


@dataclass
class CallResult:
    target: TargetCfg
    upstream_ms: float
    attempts: int = 1
    fallbacks: int = 0
    hedged: bool = False
    escalations: int = 0
    complexity: str | None = None
    wasted: list = field(default_factory=list)  # (target, prompt_tokens, completion_tokens) of calls whose answer was not used but must be billed
    data: dict | None = None
    handle: StreamHandle | None = None


def _content(data: dict | None) -> str:
    try:
        return (data["choices"][0].get("message") or {}).get("content") or ""
    except Exception:  # noqa: BLE001
        return ""


def _usage(data: dict | None) -> tuple[int, int]:
    u = (data or {}).get("usage") or {}
    p, c = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    if not (p or c):
        c = max(1, len(_content(data)) // 4)
    return p, c


_UNSURE = re.compile(r"\b(i (?:don't|do not) know|i'?m not sure|i cannot (?:help|answer)|as an ai (?:language )?model)\b", re.I)


def validate_response(data: dict, req: dict) -> tuple[bool, str]:
    """Cheap, deterministic quality gate used by cascade routing to decide whether to escalate."""
    try:
        ch = data["choices"][0]
        content = (ch.get("message") or {}).get("content") or ""
        finish = ch.get("finish_reason")
    except Exception:  # noqa: BLE001
        return False, "malformed"
    if (ch.get("message") or {}).get("tool_calls"):
        return True, "ok"
    if not content.strip():
        return False, "empty"
    if finish == "length":
        return False, "truncated"
    if finish == "content_filter":
        return False, "filtered"
    if (req.get("response_format") or {}).get("type") == "json_object":
        try:
            json.loads(content)
        except Exception:  # noqa: BLE001
            return False, "invalid_json"
    if _UNSURE.search(content[:200]):
        return False, "low_confidence"
    return True, "ok"


class Router:
    def __init__(self, cfg: GatewayConfig, providers: dict[str, ProviderClient], metrics: Metrics, sleep=asyncio.sleep):
        self.cfg, self.providers, self.metrics, self.sleep = cfg, providers, metrics, sleep
        r = cfg.resilience
        self.breakers = {n: CircuitBreaker(r.breaker_failures, r.breaker_window_s, r.breaker_cooldown_s) for n in providers}
        self.model_breakers: dict[tuple[str, str], CircuitBreaker] = {}  # per (provider, model): rate limits are per-model quotas
        self.lat_total = {n: LatencyStats() for n in providers}
        self.lat_ttft = {n: LatencyStats() for n in providers}
        self.budget = RetryBudget(r.retry_budget_ratio)
        self.routes = {rt.name: rt for rt in cfg.routes}
        self.embedder = None  # set by the app: used to compare verification samples

    # ------------------------------------------------------------------ helpers
    def targets_for(self, route: RouteCfg) -> list[TargetCfg]:
        return [t for t in route.targets if t.provider in self.providers and self.providers[t.provider].configured]

    def _sync_gauge(self, provider: str) -> None:
        self.metrics.breaker.labels(provider).set(self.breakers[provider].gauge)

    def _model_breaker(self, target: TargetCfg) -> CircuitBreaker:
        key = (target.provider, target.model)
        if key not in self.model_breakers:
            r = self.cfg.resilience
            self.model_breakers[key] = CircuitBreaker(r.breaker_failures, r.breaker_window_s, r.breaker_cooldown_s)
        return self.model_breakers[key]

    def _sync_model_gauge(self, target: TargetCfg) -> None:
        self.metrics.breaker.labels(f"{target.provider}/{target.model}").set(self._model_breaker(target).gauge)

    def _hedge_delay(self, route: RouteCfg, targets: list[TargetCfg], mode: str) -> float | None:
        if route.strategy != "hedge" or len(targets) < 2:
            return None
        stats = (self.lat_total if mode == "chat" else self.lat_ttft)[targets[0].provider]
        if route.adaptive_hedge and len(stats) >= 20:
            return max(150.0, stats.pct(0.95) or 0.0) / 1000
        return route.hedge_after_ms / 1000

    def _adaptive_order(self, route: RouteCfg, targets: list[TargetCfg], req: dict) -> tuple[list[TargetCfg], str]:
        """Classify the request up front. Targets are ordered small -> large in config.
        simple  -> small first, escalate on failure/low quality.   complex -> large first, smaller ones only as failover."""
        label, _ = classify(req, route.adaptive_max_chars, route.adaptive_keywords)
        self.metrics.routing.labels(route.name, label).inc()
        if label == "complex" and len(targets) > 1:
            return list(reversed(targets)), label
        return targets, label

    async def _attempt(self, mode: str, target: TargetCfg, req: dict, state: AttemptState) -> CallResult:
        prov, br = self.providers[target.provider], self.breakers[target.provider]
        if state.used >= self.cfg.resilience.max_attempts:
            raise UpstreamError("attempt budget exhausted", kind="budget", provider=target.provider)
        mbr = self._model_breaker(target)
        if not mbr.allow():
            self._sync_model_gauge(target)
            raise UpstreamError("model rate-limited (circuit open)", kind="circuit", provider=target.provider)
        if not br.allow():
            mbr.release()
            self._sync_gauge(target.provider)
            raise UpstreamError("circuit open", kind="circuit", provider=target.provider)
        state.used += 1
        try:
            if mode == "chat":
                data, ms = await prov.chat(target, req)
                handle = None
            else:
                handle, ms = await prov.open_stream(target, req)
                data = None
        except asyncio.CancelledError:
            br.release()
            mbr.release()
            raise
        except UpstreamError as e:
            self.metrics.upstream_errors.labels(target.provider, e.kind, e.reason).inc()
            if e.kind == "client":
                br.release()
                mbr.release()
            elif e.status == 429:  # a rate limit is about this model's quota, not the provider's health
                br.release()
                mbr.failure(e.retry_after)
                log.warning("rate limited by %s/%s (retry-after=%s s)", target.provider, target.model, e.retry_after)
            else:
                mbr.release()
                br.failure()
            self._sync_gauge(target.provider)
            self._sync_model_gauge(target)
            raise
        br.success()
        mbr.success()
        self._sync_gauge(target.provider)
        self._sync_model_gauge(target)
        (self.lat_total if mode == "chat" else self.lat_ttft)[target.provider].add(ms)
        self.metrics.upstream.labels(target.provider, target.model).observe(ms / 1000)
        return CallResult(target=target, upstream_ms=ms, data=data, handle=handle)

    async def _attempt_retry(self, mode, target, req, state, allow_retry: bool) -> CallResult:
        try:
            return await self._attempt(mode, target, req, state)
        except UpstreamError as e:
            can = (allow_retry and e.kind == "transient" and e.status != 429 and state.used < self.cfg.resilience.max_attempts
                   and self.budget.can_retry() and self.breakers[target.provider].state == "closed")
            if not can:
                raise
            self.budget.note_retry()
            await self.sleep(self.cfg.resilience.retry_backoff_ms / 1000 * (0.5 + random.random()))
            return await self._attempt(mode, target, req, state)

    @staticmethod
    async def _cleanup(res: CallResult) -> None:
        if res.handle is not None:
            await res.handle.close()

    async def _race(self, mode: str, targets: list[TargetCfg], req: dict, delay: float | None, state: AttemptState) -> CallResult:
        errors: list[UpstreamError] = []
        tasks: dict[asyncio.Task, int] = {}
        hedge_idx: set[int] = set()
        launched = 0

        def launch(is_hedge: bool = False) -> None:
            nonlocal launched
            i, launched = launched, launched + 1
            if is_hedge:
                hedge_idx.add(i)
            t = asyncio.create_task(self._attempt_retry(mode, targets[i], req, state, allow_retry=len(targets) == 1))
            tasks[t] = i

        launch()
        try:
            while True:
                can_more = launched < len(targets)
                timeout = delay if (can_more and delay is not None) else None
                done, _ = await asyncio.wait(set(tasks), timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                winner: tuple[int, CallResult] | None = None
                for t in done:
                    i = tasks.pop(t)
                    exc = t.exception()
                    if exc is None:
                        if winner is None:
                            winner = (i, t.result())
                        else:
                            await self._cleanup(t.result())
                    elif isinstance(exc, UpstreamError):
                        if exc.kind == "client":
                            raise ClientRequestError(exc.status or 400, str(exc), exc.body)
                        errors.append(exc)
                    else:
                        raise exc
                if winner is not None:
                    i, res = winner
                    res.attempts, res.fallbacks, res.hedged = state.used, len(errors), i in hedge_idx
                    return res
                if not done:  # hedge timer fired while the primary is still in flight
                    if can_more and self.budget.can_retry():
                        self.budget.note_retry()
                        launch(is_hedge=True)
                    else:
                        delay = None
                    continue
                if tasks:
                    continue
                if can_more:
                    launch()
                    continue
                raise AllUpstreamsFailed(errors)
        finally:
            pending = list(tasks)
            for t in pending:
                t.cancel()
            if pending:
                for r in await asyncio.gather(*pending, return_exceptions=True):
                    if isinstance(r, CallResult):
                        await self._cleanup(r)

    # ------------------------------------------------------------------ public API
    def _fallback_targets(self, route: RouteCfg) -> list[TargetCfg]:
        return [t for t in route.fallback if t.provider in self.providers and self.providers[t.provider].configured]

    async def complete(self, route: RouteCfg, req: dict) -> CallResult:
        try:
            return await self._complete_primary(route, req)
        except AllUpstreamsFailed as e:
            fb = self._fallback_targets(route)
            if not fb:
                raise
            self.metrics.escalations.labels(route.name, "fallback_pool").inc()
            res = await self._race("chat", fb, req, None, AttemptState())
            res.fallbacks += max(1, len(e.errors))
            self._observe(route, res)
            return res

    async def _complete_primary(self, route: RouteCfg, req: dict) -> CallResult:
        targets = self.targets_for(route)
        if not targets:
            raise AllUpstreamsFailed([UpstreamError("no configured providers for route", kind="circuit")])
        self.budget.note_request()
        state = AttemptState()
        if route.strategy == "adaptive":
            order, label = self._adaptive_order(route, targets, req)
            if label == "simple":
                res = await self._cascade(route, order, req, state)
            else:
                res = await self._race("chat", order, req, None, state)
            res.complexity = label
        elif route.strategy == "cascade":
            res = await self._cascade(route, targets, req, state)
        else:
            res = await self._race("chat", targets, req, self._hedge_delay(route, targets, "chat"), state)
        self._observe(route, res)
        return res

    async def open_stream(self, route: RouteCfg, req: dict) -> CallResult:
        try:
            return await self._open_stream_primary(route, req)
        except AllUpstreamsFailed as e:
            fb = self._fallback_targets(route)
            if not fb:
                raise
            self.metrics.escalations.labels(route.name, "fallback_pool").inc()
            res = await self._race("stream", fb, req, None, AttemptState())
            res.fallbacks += max(1, len(e.errors))
            self.metrics.ttft.labels(route.name, res.target.provider).observe(res.upstream_ms / 1000)
            self._observe(route, res)
            return res

    async def _open_stream_primary(self, route: RouteCfg, req: dict) -> CallResult:
        """Streaming: fallback/hedge happen only until the first chunk; cascade degrades to plain fallback."""
        targets = self.targets_for(route)
        if not targets:
            raise AllUpstreamsFailed([UpstreamError("no configured providers for route", kind="circuit")])
        self.budget.note_request()
        label = None
        if route.strategy == "adaptive":
            targets, label = self._adaptive_order(route, targets, req)
        res = await self._race("stream", targets, req, self._hedge_delay(route, targets, "stream"), AttemptState())
        res.complexity = label
        self.metrics.ttft.labels(route.name, res.target.provider).observe(res.upstream_ms / 1000)
        self._observe(route, res)
        return res

    def _observe(self, route: RouteCfg, res: CallResult) -> None:
        if res.fallbacks:
            self.metrics.fallbacks.labels(route.name).inc()
        if route.strategy == "hedge" and len(route.targets) > 1:
            self.metrics.hedge_wins.labels(route.name, "hedge" if res.hedged else "primary").inc()

    async def _attempt_with_sample(self, route: RouteCfg, t: TargetCfg, req: dict, state: AttemptState):
        """Call target t and, in parallel, draw one extra sample at a higher temperature (no added latency)."""
        t1 = asyncio.create_task(self._attempt_retry("chat", t, req, state, allow_retry=False))
        t2 = asyncio.create_task(self._attempt("chat", t, {**req, "temperature": route.verify_temperature}, AttemptState()))
        r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
        if isinstance(r1, BaseException):
            raise r1
        return r1, (r2 if isinstance(r2, CallResult) else None)  # a failed sample is inconclusive, not a failure

    async def _cascade(self, route: RouteCfg, targets: list[TargetCfg], req: dict, state: AttemptState) -> CallResult:
        errors: list[UpstreamError] = []
        last: CallResult | None = None
        last_entry: tuple | None = None
        wasted: list[tuple[TargetCfg, int, int]] = []  # billed but unused: rejected answers and verification samples
        esc = 0
        for i, t in enumerate(targets):
            is_last = i == len(targets) - 1
            sample: CallResult | None = None
            try:
                if route.verify == "agree" and not is_last:
                    res, sample = await self._attempt_with_sample(route, t, req, state)
                else:
                    res = await self._attempt_retry("chat", t, req, state, allow_retry=False)
            except UpstreamError as e:
                if e.kind == "client":
                    raise ClientRequestError(e.status or 400, str(e), e.body) from e
                errors.append(e)
                esc += 1
                self.metrics.escalations.labels(route.name, "error").inc()
                continue
            if sample is not None:
                wasted.append((t, *_usage(sample.data)))  # the extra sample costs money whatever the outcome
            ok, reason = validate_response(res.data or {}, req)
            if ok and sample is not None and validate_response(sample.data or {}, req)[0]:
                if not await answers_agree(_content(res.data), _content(sample.data), self.embedder, route.verify_similarity):
                    ok, reason = False, "disagree"
            res.escalations, res.fallbacks, res.attempts = esc, len(errors), state.used
            if ok or is_last:
                res.wasted = wasted
                return res
            last_entry = (t, *_usage(res.data))
            wasted.append(last_entry)
            last = res
            esc += 1
            self.metrics.escalations.labels(route.name, reason).inc()
        if last is not None:
            wasted.remove(last_entry)  # this answer is the one we return, so it is not "wasted"
            last.wasted = wasted
            return last
        raise AllUpstreamsFailed(errors)

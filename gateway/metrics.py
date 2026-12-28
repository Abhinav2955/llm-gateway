"""Prometheus instruments (per-app registry so tests can build many apps) + in-memory live stats for /public/stats."""
from __future__ import annotations

import time
from collections import Counter, deque

from prometheus_client import CollectorRegistry, Gauge, Histogram, generate_latest
from prometheus_client import Counter as PCounter

_LAT = (0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
_FAST = (0.0002, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        r = self.registry
        self.requests = PCounter("gateway_requests_total", "Requests", ["route", "status", "cache", "stream"], registry=r)
        self.duration = Histogram("gateway_request_duration_seconds", "End-to-end latency", ["route", "cache"], buckets=_LAT, registry=r)
        self.overhead = Histogram("gateway_overhead_seconds", "Gateway time excluding upstream", ["cache"], buckets=_FAST, registry=r)
        self.ttft = Histogram("gateway_ttft_seconds", "Time to first chunk/byte from upstream", ["route", "provider"], buckets=_LAT, registry=r)
        self.upstream = Histogram("gateway_upstream_latency_seconds", "Upstream call latency", ["provider", "model"], buckets=_LAT, registry=r)
        self.tokens = PCounter("gateway_tokens_total", "Tokens", ["route", "type"], registry=r)
        self.cost = PCounter("gateway_cost_usd_total", "Accounted cost of upstream calls", ["route"], registry=r)
        self.avoided = PCounter("gateway_cost_avoided_usd_total", "Accounted cost avoided by cache", ["route", "layer"], registry=r)
        self.cache_events = PCounter("gateway_cache_events_total", "Cache outcomes", ["layer", "result"], registry=r)
        self.similarity = Histogram("gateway_semantic_similarity", "Best cosine similarity seen", ["result"], buckets=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.96, 0.98, 1.0), registry=r)
        self.fallbacks = PCounter("gateway_fallbacks_total", "Requests served after a failed attempt", ["route"], registry=r)
        self.hedge_wins = PCounter("gateway_hedge_wins_total", "Hedge race winners", ["route", "winner"], registry=r)
        self.escalations = PCounter("gateway_cascade_escalations_total", "Cascade escalations", ["route", "reason"], registry=r)
        self.routing = PCounter("gateway_routing_decisions_total", "Adaptive routing decisions", ["route", "decision"], registry=r)
        self.upstream_errors = PCounter("gateway_upstream_errors_total", "Upstream errors", ["provider", "kind", "reason"], registry=r)
        self.breaker = Gauge("gateway_breaker_state", "0 closed, 1 half-open, 2 open", ["provider"], registry=r)
        self.limited = PCounter("gateway_rate_limited_total", "Rejected by limiter/budget", ["reason"], registry=r)
        self.pii = PCounter("gateway_pii_masked_total", "PII spans masked", ["type"], registry=r)
        self.embed = Histogram("gateway_embed_seconds", "Semantic-cache embedding time per lookup", buckets=_FAST + (1, 2.5, 5), registry=r)
        self.coalesced = PCounter("gateway_coalesced_total", "Requests served by joining an in-flight identical request", registry=r)

    def render(self) -> bytes:
        return generate_latest(self.registry)


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(len(s) - 1, int(q * len(s)))], 2)


class LiveStats:
    """Since-boot counters + recent latency windows for the public dashboard."""

    def __init__(self):
        self.started = time.time()
        self.total = 0
        self.errors = 0
        self.layers: Counter = Counter()  # miss/exact/semantic/coalesced
        self.tokens_in = self.tokens_out = 0
        self.cost = self.avoided = 0.0
        self.fallbacks = self.hedge_wins = 0
        self.lat: dict[str, deque] = {k: deque(maxlen=1000) for k in ("hit", "miss")}
        self.overhead: deque = deque(maxlen=1000)
        self.embed: deque = deque(maxlen=1000)
        self.recent: deque = deque(maxlen=20)

    def record(self, ev: dict) -> None:
        self.total += 1
        if ev["status"] >= 400:
            self.errors += 1
        layer = ev["cache_layer"]
        self.layers[layer] += 1
        self.tokens_in += ev["prompt_tokens"]
        self.tokens_out += ev["completion_tokens"]
        self.cost += ev["cost_usd"]
        self.avoided += ev["avoided_usd"]
        self.fallbacks += 1 if ev.get("fallbacks") else 0
        self.hedge_wins += 1 if ev.get("hedged") else 0
        if ev["status"] < 400:
            self.lat["hit" if layer in ("exact", "semantic", "coalesced") else "miss"].append(ev["latency_ms"])
            if ev.get("clean", True):
                self.overhead.append(ev["overhead_ms"])

    def record_embed(self, ms: float) -> None:
        self.embed.append(ms)

    def snapshot(self) -> dict:
        hits = self.layers["exact"] + self.layers["semantic"] + self.layers["coalesced"]
        ok = max(1, self.total - self.errors)
        return {
            "uptime_s": int(time.time() - self.started),
            "requests": self.total,
            "errors": self.errors,
            "cache": {"hit_rate": round(hits / ok, 4), **{k: self.layers[k] for k in ("exact", "semantic", "coalesced", "miss")}},
            "latency_ms": {
                "hit_p50": _pct(self.lat["hit"], 0.5), "hit_p95": _pct(self.lat["hit"], 0.95),
                "miss_p50": _pct(self.lat["miss"], 0.5), "miss_p95": _pct(self.lat["miss"], 0.95),
                "gateway_overhead_p50": _pct(self.overhead, 0.5), "gateway_overhead_p95": _pct(self.overhead, 0.95),
                "embed_p50": _pct(self.embed, 0.5),
            },
            "tokens": {"prompt": self.tokens_in, "completion": self.tokens_out},
            "cost_usd": round(self.cost, 6),
            "cost_avoided_usd": round(self.avoided, 6),
            "fallback_served": self.fallbacks,
            "hedge_wins": self.hedge_wins,
        }

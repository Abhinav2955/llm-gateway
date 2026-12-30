"""OpenAI-compatible upstream client with explicit error classification and streaming handles."""
from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator, Mapping

import httpx

from .config import ProviderCfg, TargetCfg


class UpstreamError(Exception):
    """kind: transient (retry/fallback) | auth (provider misconfigured -> fallback) | client (bad request, do not retry)
    | circuit (breaker open) | budget (attempt budget exhausted)."""

    def __init__(self, message: str, *, status: int | None = None, kind: str = "transient", body: dict | None = None,
                 provider: str | None = None, retry_after: float | None = None, reason: str | None = None):
        super().__init__(message)
        self.status, self.kind, self.body, self.provider, self.retry_after = status, kind, body, provider, retry_after
        if reason is None:  # coarse label for metrics: why did the upstream call fail?
            reason = ("rate_limited" if status == 429 else "server_error" if status and status >= 500 else
                      kind if kind in ("auth", "client", "circuit", "budget") else "other")
        self.reason = reason


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header (HTTP-date form is ignored). Capped by the breaker, not here."""
    try:
        v = float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
    return v if v is not None and v > 0 else None


def classify_status(status: int) -> str:
    if status in (401, 403):
        return "auth"
    if status in (408, 409, 425, 429) or status >= 500:
        return "transient"
    return "client"


def _parse_body(raw: bytes) -> dict | None:
    try:
        v = json.loads(raw)
        if isinstance(v, list) and v and isinstance(v[0], dict):  # Gemini wraps errors as [{...}]
            v = v[0]
        return v if isinstance(v, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _raise_for_status(status: int, raw: bytes, provider: str, headers=None) -> None:
    if status < 400:
        return
    body = _parse_body(raw)
    msg = ((body or {}).get("error") or {}).get("message") if body else None
    ra = parse_retry_after(headers.get("retry-after")) if headers is not None else None
    raise UpstreamError(msg or f"upstream HTTP {status}", status=status, kind=classify_status(status), body=body,
                        provider=provider, retry_after=ra)


class StreamHandle:
    def __init__(self, resp: httpx.Response, lines: AsyncIterator[str], first: str):
        self._resp, self._lines, self.first, self.closed = resp, lines, first, False

    async def iterate(self) -> AsyncIterator[str]:
        try:
            yield self.first
            async for line in self._lines:
                if line.startswith("data:"):
                    yield line
        finally:
            await self.close()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._resp.aclose()


class ProviderClient:
    def __init__(self, cfg: ProviderCfg, client: httpx.AsyncClient | None = None, env: Mapping[str, str] | None = None):
        env = os.environ if env is None else env
        self.cfg = cfg
        key = env.get(cfg.api_key_env) if cfg.api_key_env else None
        self.configured = cfg.api_key_env is None or bool(key)
        if client is None:
            headers = {"Content-Type": "application/json", **cfg.headers}
            if key:
                headers["Authorization"] = f"Bearer {key}"
            client = httpx.AsyncClient(
                base_url=cfg.base_url.rstrip("/") + "/", headers=headers,
                timeout=httpx.Timeout(connect=cfg.connect_timeout, read=cfg.first_byte_timeout, write=10.0, pool=5.0),
                limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
            )
        self.client = client

    def _payload(self, target: TargetCfg, req: dict, stream: bool) -> dict:
        p = {**target.params, **req}  # per-target defaults, overridden by whatever the client sent
        p["model"], p["stream"] = target.model, stream
        if stream and self.cfg.stream_usage:
            p["stream_options"] = {"include_usage": True}
        else:
            p.pop("stream_options", None)
        return p

    async def chat(self, target: TargetCfg, req: dict) -> tuple[dict, float]:
        t0 = time.perf_counter()
        try:
            r = await self.client.post("chat/completions", json=self._payload(target, req, False))
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout: {type(e).__name__}", provider=self.cfg.name, reason="timeout") from e
        except httpx.TransportError as e:
            raise UpstreamError(f"transport error: {type(e).__name__}", provider=self.cfg.name, reason="network") from e
        _raise_for_status(r.status_code, r.content, self.cfg.name, r.headers)
        data = _parse_body(r.content)
        if not data or "choices" not in data:
            raise UpstreamError("malformed upstream response", status=r.status_code, provider=self.cfg.name)
        return data, (time.perf_counter() - t0) * 1000

    async def open_stream(self, target: TargetCfg, req: dict) -> tuple[StreamHandle, float]:
        t0 = time.perf_counter()
        try:
            r = self.client.build_request("POST", "chat/completions", json=self._payload(target, req, True))
            resp = await self.client.send(r, stream=True)
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout: {type(e).__name__}", provider=self.cfg.name, reason="timeout") from e
        except httpx.TransportError as e:
            raise UpstreamError(f"transport error: {type(e).__name__}", provider=self.cfg.name, reason="network") from e
        if resp.status_code >= 400:
            raw = await resp.aread()
            await resp.aclose()
            _raise_for_status(resp.status_code, raw, self.cfg.name, resp.headers)
        lines = resp.aiter_lines()
        try:
            async for line in lines:
                if line.startswith("data:"):
                    return StreamHandle(resp, lines, line), (time.perf_counter() - t0) * 1000
        except httpx.TransportError as e:
            await resp.aclose()
            raise UpstreamError(f"stream error before first chunk: {type(e).__name__}", provider=self.cfg.name) from e
        await resp.aclose()
        raise UpstreamError("empty upstream stream", provider=self.cfg.name)

    async def aclose(self) -> None:
        await self.client.aclose()

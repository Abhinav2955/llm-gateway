"""Tiny KV abstraction: in-memory (single instance) or Redis (multi instance). Fails open on Redis errors."""
from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from typing import Any

log = logging.getLogger("gateway.store")


class MemoryStore:
    kind = "memory"

    def __init__(self, max_entries: int = 20_000):
        self._d: OrderedDict[str, tuple[Any, float | None]] = OrderedDict()
        self._max = max_entries

    def _live(self, key: str) -> tuple[Any, float | None] | None:
        item = self._d.get(key)
        if item is None:
            return None
        if item[1] is not None and item[1] <= time.time():
            self._d.pop(key, None)
            return None
        return item

    async def get(self, key: str) -> Any | None:
        item = self._live(key)
        if item is None:
            return None
        self._d.move_to_end(key)
        return item[0]

    async def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        self._d[key] = (value, time.time() + ttl if ttl else None)
        self._d.move_to_end(key)
        while len(self._d) > self._max:
            self._d.popitem(last=False)

    async def incr(self, key: str, amount: int = 1, ttl: float | None = None) -> int:
        item = self._live(key)
        if item is None:
            self._d[key] = (amount, time.time() + ttl if ttl else None)
            return amount
        val = int(item[0]) + amount
        self._d[key] = (val, item[1])
        return val

    async def delete(self, key: str) -> None:
        self._d.pop(key, None)

    async def clear_prefix(self, prefix: str) -> int:
        keys = [k for k in self._d if k.startswith(prefix)]
        for k in keys:
            self._d.pop(k, None)
        return len(keys)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisStore:
    kind = "redis"

    def __init__(self, url: str):
        import redis.asyncio as aioredis

        self._r = aioredis.from_url(url, decode_responses=True, socket_timeout=1.5, socket_connect_timeout=1.5)
        self.errors = 0

    def _err(self, op: str, e: Exception) -> None:
        self.errors += 1
        log.warning("redis %s failed (failing open): %s", op, e)

    async def get(self, key: str) -> Any | None:
        try:
            raw = await self._r.get(key)
            return None if raw is None else json.loads(raw)
        except Exception as e:  # noqa: BLE001
            self._err("get", e)
            return None

    async def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        try:
            await self._r.set(key, json.dumps(value), ex=int(ttl) if ttl else None)
        except Exception as e:  # noqa: BLE001
            self._err("set", e)

    async def incr(self, key: str, amount: int = 1, ttl: float | None = None) -> int:
        try:
            val = await self._r.incrby(key, amount)
            if ttl and val == amount:
                await self._r.expire(key, int(ttl))
            return int(val)
        except Exception as e:  # noqa: BLE001
            self._err("incr", e)
            return 0  # fail open: do not rate-limit when the store is down

    async def delete(self, key: str) -> None:
        try:
            await self._r.delete(key)
        except Exception as e:  # noqa: BLE001
            self._err("delete", e)

    async def clear_prefix(self, prefix: str) -> int:
        n = 0
        try:
            async for k in self._r.scan_iter(match=prefix + "*", count=500):
                await self._r.delete(k)
                n += 1
        except Exception as e:  # noqa: BLE001
            self._err("clear_prefix", e)
        return n

    async def ping(self) -> bool:
        try:
            return bool(await self._r.ping())
        except Exception:  # noqa: BLE001
            return False

    async def close(self) -> None:
        try:
            await self._r.aclose()
        except Exception:  # noqa: BLE001
            pass


def make_store(redis_url: str | None, max_entries: int = 20_000):
    return RedisStore(redis_url) if redis_url else MemoryStore(max_entries)

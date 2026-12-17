"""Persistence: API keys + usage log. SQLite for dev, Postgres (Neon) in prod. Schema via create_all (no Alembic)."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    Integer,
    LargeBinary,
    String,
    Text,
    delete,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

log = logging.getLogger("gateway.db")


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100))
    tenant: Mapped[str] = mapped_column(String(100), index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    prefix: Mapped[str] = mapped_column(String(12))
    rpm: Mapped[int] = mapped_column(Integer)
    daily_tokens: Mapped[int] = mapped_column(Integer)
    daily_usd: Mapped[float] = mapped_column(Float)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class UsageLog(Base):
    __tablename__ = "usage_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    request_id: Mapped[str] = mapped_column(String(40))
    key_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    tenant: Mapped[str] = mapped_column(String(100))
    route: Mapped[str] = mapped_column(String(100))
    model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(60), nullable=True)
    cache_layer: Mapped[str] = mapped_column(String(16))
    status: Mapped[int] = mapped_column(Integer)
    stream: Mapped[bool] = mapped_column(Boolean, default=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    avoided_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    upstream_ms: Mapped[float] = mapped_column(Float, default=0.0)
    overhead_ms: Mapped[float] = mapped_column(Float, default=0.0)
    fallbacks: Mapped[int] = mapped_column(Integer, default=0)
    hedged: Mapped[bool] = mapped_column(Boolean, default=False)
    error: Mapped[str | None] = mapped_column(String(300), nullable=True)


class CacheEntry(Base):
    """Opt-in persisted cache (CACHE_PERSIST=1). prompt_text is the PII-masked prompt; rows expire with the cache TTL."""
    __tablename__ = "cache_entries"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ekey: Mapped[str] = mapped_column(String(80), index=True)
    tenant: Mapped[str] = mapped_column(String(100), index=True)
    route: Mapped[str] = mapped_column(String(100))
    partition: Mapped[str | None] = mapped_column(String(64), nullable=True)
    prompt_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedder: Mapped[str | None] = mapped_column(String(20), nullable=True)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    entry: Mapped[dict] = mapped_column(JSON)
    created_ts: Mapped[float] = mapped_column(Float, index=True)
    expires_ts: Mapped[float] = mapped_column(Float, index=True)


_USAGE_COLS = {c.name for c in UsageLog.__table__.columns} - {"id", "ts"}


class Database:
    def __init__(self, url: str):
        kw = {}
        if url.startswith("postgresql"):
            kw = dict(pool_size=3, max_overflow=2, pool_pre_ping=True, pool_recycle=240)  # Neon drops idle conns
        self.engine: AsyncEngine = create_async_engine(url, **kw)
        self.sessions = async_sessionmaker(self.engine, expire_on_commit=False)
        self.ok = False

    async def init(self, attempts: int = 4) -> None:
        """create_all with retries: two instances booting on an empty DB race on CREATE TABLE (Postgres catalog unique violation)."""
        for i in range(attempts):
            try:
                async with self.engine.begin() as conn:
                    await conn.run_sync(Base.metadata.create_all)
                self.ok = True
                return
            except Exception as e:  # noqa: BLE001
                if i == attempts - 1:
                    raise
                log.info("db init attempt %d failed (%s); retrying", i + 1, type(e).__name__)
                await asyncio.sleep(0.4 + random.random() * 0.8)

    async def dispose(self) -> None:
        await self.engine.dispose()

    async def ping(self) -> bool:
        try:
            async with self.sessions() as s:
                await s.execute(select(1))
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---- keys
    async def create_key(self, *, name: str, tenant: str, key: str, rpm: int, daily_tokens: int, daily_usd: float) -> ApiKey:
        row = ApiKey(name=name, tenant=tenant, key_hash=hash_key(key), prefix=key[:10], rpm=rpm,
                     daily_tokens=daily_tokens, daily_usd=daily_usd)
        async with self.sessions() as s:
            s.add(row)
            await s.commit()
        return row

    async def ensure_key(self, *, name: str, tenant: str, key: str, rpm: int, daily_tokens: int, daily_usd: float) -> None:
        if await self.find_key(hash_key(key)) is None:
            await self.create_key(name=name, tenant=tenant, key=key, rpm=rpm, daily_tokens=daily_tokens, daily_usd=daily_usd)

    async def find_key(self, key_hash: str) -> ApiKey | None:
        async with self.sessions() as s:
            return (await s.execute(select(ApiKey).where(ApiKey.key_hash == key_hash))).scalar_one_or_none()

    async def list_keys(self) -> list[ApiKey]:
        async with self.sessions() as s:
            return list((await s.execute(select(ApiKey).order_by(ApiKey.id))).scalars())

    async def revoke_key(self, key_id: int) -> bool:
        async with self.sessions() as s:
            r = await s.execute(update(ApiKey).where(ApiKey.id == key_id).values(active=False))
            await s.commit()
            return r.rowcount > 0

    # ---- persisted cache
    async def insert_cache_entries(self, rows: list[dict]) -> None:
        if rows:
            async with self.sessions() as s:
                await s.execute(insert(CacheEntry), rows)
                await s.commit()

    async def load_cache_entries(self, limit: int) -> list[CacheEntry]:
        import time as _t

        q = select(CacheEntry).where(CacheEntry.expires_ts > _t.time()).order_by(CacheEntry.created_ts.desc()).limit(limit)
        async with self.sessions() as s:
            return list((await s.execute(q)).scalars())

    async def purge_expired_cache(self) -> int:
        import time as _t

        async with self.sessions() as s:
            r = await s.execute(delete(CacheEntry).where(CacheEntry.expires_ts <= _t.time()))
            await s.commit()
            return r.rowcount or 0

    async def purge_cache(self) -> int:
        async with self.sessions() as s:
            r = await s.execute(delete(CacheEntry))
            await s.commit()
            return r.rowcount or 0

    # ---- usage
    async def insert_usage(self, events: list[dict]) -> None:
        if not events:
            return
        rows = [{k: v for k, v in e.items() if k in _USAGE_COLS} for e in events]
        async with self.sessions() as s:
            await s.execute(insert(UsageLog), rows)
            await s.commit()

    async def today_billed_usage(self) -> list[tuple]:
        """(key_id, tenant, tokens, cost_usd) billed so far today (UTC): used to restore budget counters after a restart."""
        start = _now().replace(hour=0, minute=0, second=0, microsecond=0)
        q = (select(UsageLog.key_id, UsageLog.tenant, func.sum(UsageLog.prompt_tokens + UsageLog.completion_tokens),
                    func.sum(UsageLog.cost_usd))
             .where(UsageLog.ts >= start, UsageLog.cache_layer == "miss", UsageLog.status < 400)
             .group_by(UsageLog.key_id, UsageLog.tenant))
        async with self.sessions() as s:
            return [tuple(r) for r in (await s.execute(q)).all()]

    async def usage_summary(self, hours: int = 24) -> list[dict]:
        since = _now() - timedelta(hours=hours)
        q = (select(UsageLog.route, UsageLog.cache_layer, func.count(), func.sum(UsageLog.prompt_tokens),
                    func.sum(UsageLog.completion_tokens), func.sum(UsageLog.cost_usd), func.sum(UsageLog.avoided_usd),
                    func.avg(UsageLog.latency_ms), func.max(UsageLog.latency_ms))
             .where(UsageLog.ts >= since).group_by(UsageLog.route, UsageLog.cache_layer))
        async with self.sessions() as s:
            rows = (await s.execute(q)).all()
        return [dict(route=r[0], cache_layer=r[1], requests=r[2], prompt_tokens=int(r[3] or 0), completion_tokens=int(r[4] or 0),
                     cost_usd=round(float(r[5] or 0), 6), avoided_usd=round(float(r[6] or 0), 6),
                     avg_latency_ms=round(float(r[7] or 0), 2), max_latency_ms=round(float(r[8] or 0), 2)) for r in rows]

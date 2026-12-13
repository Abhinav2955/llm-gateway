"""Non-blocking usage recorder: live stats immediately, DB writes batched in the background
(so a cold serverless Postgres never sits on the request path)."""
from __future__ import annotations

import asyncio
import logging

from .db import Database
from .metrics import LiveStats

log = logging.getLogger("gateway.usage")


class UsageRecorder:
    def __init__(self, db: Database, stats: LiveStats, flush_interval_s: float):
        self.db, self.stats, self.interval = db, stats, flush_interval_s
        self.queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=20_000)
        self.dropped = 0
        self._task: asyncio.Task | None = None

    def record(self, ev: dict) -> None:
        self.stats.record(ev)
        try:
            self.queue.put_nowait(ev)
        except asyncio.QueueFull:
            self.dropped += 1

    async def flush(self) -> None:
        batch: list[dict] = []
        while not self.queue.empty() and len(batch) < 1000:
            batch.append(self.queue.get_nowait())
        if not batch:
            return
        try:
            await self.db.insert_usage(batch)
        except Exception as e:  # noqa: BLE001
            self.dropped += len(batch)
            log.warning("usage flush failed, dropped %d events: %s", len(batch), e)

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            await self.flush()

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        await self.flush()

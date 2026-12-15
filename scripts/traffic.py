"""Generate mixed, realistic traffic so the Grafana dashboard fills up (cache hits, misses, failovers, hedges, cascade).
  python scripts/traffic.py --base-url http://localhost:8080 --key gw_local_dev_key --minutes 3
Works against the local/compose config (routes: fast, resilient, hedged, auto, adaptive)."""
from __future__ import annotations

import argparse
import asyncio
import random
import time
from collections import Counter

import httpx

POOL = [f"Explain topic {i} in one short sentence" for i in range(25)]
COMPLEX = ["Please analyze the trade-offs of design {i} step by step", "Implement an algorithm for task {i}"]


def pick(n: int) -> tuple[str, str]:
    r = random.random()
    if r < 0.35:
        q = random.choice(POOL)
        return "fast", random.choice([q, q.lower(), q + "?", "  " + q])   # exact + near-duplicate (semantic) hits
    if r < 0.55:
        return "fast", f"unique question number {n} {random.random()}"
    if r < 0.70:
        return "resilient", f"flaky route request {n} {random.random()}"
    if r < 0.80:
        return "hedged", f"hedged request {n} {random.random()}"
    if r < 0.90:
        return "adaptive", random.choice(["What is the capital of country {i}?", *COMPLEX]).format(i=random.randint(0, 40))
    return "auto", f"cascade request {n} {random.random()}"


async def worker(c: httpx.AsyncClient, key: str, stop: float, stats: Counter, wid: int) -> None:
    n = wid * 100000
    while time.time() < stop:
        n += 1
        route, q = pick(n)
        stream_req = route == "fast" and q.startswith("unique question") and random.random() < 0.5  # fills the TTFT panel
        try:
            body = {"model": route, "messages": [{"role": "user", "content": q}], **({"stream": True} if stream_req else {})}
            if stream_req:
                async with c.stream("POST", "/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=30) as r:
                    async for _ in r.aiter_lines():
                        pass
                    stats[(r.status_code, "stream:" + r.headers.get("x-gateway-cache", "-"))] += 1
            else:
                r = await c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body, timeout=30)
                stats[(r.status_code, r.headers.get("x-gateway-cache", "-"))] += 1
        except httpx.HTTPError as e:
            stats[("error", type(e).__name__)] += 1
        await asyncio.sleep(random.uniform(0.05, 0.4))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8080")
    ap.add_argument("--key", default="gw_local_dev_key")
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    stats: Counter = Counter()
    stop = time.time() + a.minutes * 60
    async with httpx.AsyncClient(base_url=a.base_url) as c:
        await asyncio.gather(*[worker(c, a.key, stop, stats, i) for i in range(a.workers)])
    print("done. (status, cache layer) -> count")
    for k, v in sorted(stats.items(), key=str):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    asyncio.run(main())

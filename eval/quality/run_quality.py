"""Deterministic answer-quality eval of gateway routes against live providers (no LLM judge => no judge bias).
Compares routes on accuracy / latency / accounted cost; shows what the cascade route buys you.

  python -m eval.quality.run_quality --base-url https://YOUR.onrender.com --key $GATEWAY_KEY --routes fast,smart,auto
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

HERE = Path(__file__).parent


def _num(text: str) -> float | None:
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return float(m[-1].replace(",", "")) if m else None


def _json(text: str):
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    return json.loads(t)


def check(c: dict, text: str) -> bool:
    low = text.lower()
    t = c["type"]
    try:
        if t == "contains_any":
            return any(v.lower() in low for v in c["values"])
        if t == "contains_all":
            return all(v.lower() in low for v in c["values"])
        if t == "contains_at_least":
            return sum(v.lower() in low for v in c["values"]) >= c["n"]
        if t == "regex":
            return re.search(c["pattern"], text, re.I | re.M) is not None
        if t == "number":
            n = _num(text)
            return n is not None and abs(n - c["value"]) < 1e-6
        if t == "json_keys":
            obj = _json(text)
            return isinstance(obj, dict) and all(k in obj for k in c["keys"])
        if t == "max_words":
            return len(text.split()) <= c["value"]
        if t == "exact_words":
            return len(re.findall(r"[A-Za-z0-9'\-]+", text)) == c["value"]
        if t == "line_count":
            return len([ln for ln in text.splitlines() if ln.strip()]) == c["value"]
        if t == "no_match":
            return re.search(c["pattern"], text) is None
        if t == "json_equals":
            cur = _json(text)
            for part in c["path"].split("."):
                cur = cur[part]
            return cur == c["value"]
    except Exception:  # noqa: BLE001
        return False
    raise ValueError(f"unknown check {t}")


def run_route(client: httpx.Client, base: str, key: str, route: str, cases: list[dict], sleep: float) -> dict:
    rows = []
    for case in cases:
        body = {"model": route, "temperature": 0, "max_tokens": 1000, "messages": [{"role": "user", "content": case["prompt"]}]}
        h = {"Authorization": f"Bearer {key}", "x-gateway-cache": "bypass"}
        t0 = time.perf_counter()
        r = client.post(f"{base}/v1/chat/completions", json=body, headers=h)
        if r.status_code == 429:
            time.sleep(min(30, float(r.headers.get("retry-after", 5))))
            r = client.post(f"{base}/v1/chat/completions", json=body, headers=h)
        ms = (time.perf_counter() - t0) * 1000
        text = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else ""
        rows.append({"id": case["id"], "status": r.status_code, "ok": r.status_code == 200 and all(check(c, text) for c in case["checks"]),
                     "latency_ms": round(ms), "cost_usd": float(r.headers.get("x-gateway-cost-usd", 0) or 0),
                     "model": r.headers.get("x-gateway-model"), "answer": text[:160]})
        time.sleep(sleep)
    lat = [r["latency_ms"] for r in rows]
    return {"route": route, "accuracy": round(sum(r["ok"] for r in rows) / len(rows), 4), "n": len(rows),
            "errors": sum(r["status"] != 200 for r in rows), "latency_p50_ms": round(statistics.median(lat)),
            "latency_p95_ms": sorted(lat)[int(0.95 * (len(lat) - 1))], "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
            "models_used": sorted({r["model"] for r in rows if r["model"]}), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--key", required=True)
    ap.add_argument("--routes", default="fast,smart,auto")
    ap.add_argument("--sleep", type=float, default=0.5, help="pause between calls (free tiers rate-limit)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--golden", default="golden.jsonl", help="file inside eval/quality/ (e.g. hard.jsonl)")
    a = ap.parse_args()
    cases = [json.loads(line) for line in (HERE / a.golden).read_text(encoding="utf-8").splitlines() if line.strip()]
    cases = cases[: a.limit] if a.limit else cases
    with httpx.Client(timeout=90) as client:
        results = [run_route(client, a.base_url.rstrip("/"), a.key, r, cases, a.sleep) for r in a.routes.split(",")]
    print(f"{'route':10} {'acc':>6} {'err':>4} {'p50 ms':>8} {'p95 ms':>8} {'cost $':>10}  models")
    for r in results:
        print(f"{r['route']:10} {r['accuracy']:>6.2f} {r['errors']:>4} {r['latency_p50_ms']:>8} {r['latency_p95_ms']:>8} {r['cost_usd']:>10.6f}  {','.join(r['models_used'])}")
    by = {r["route"]: r for r in results}
    if "auto" in by and "smart" in by and by["smart"]["accuracy"] and by["smart"]["cost_usd"]:
        print(f"\ncascade (auto) vs smart: accuracy {by['auto']['accuracy'] / by['smart']['accuracy']:.0%} of smart, "
              f"cost {by['auto']['cost_usd'] / by['smart']['cost_usd']:.0%} of smart")
    out = HERE.parent / "results" / f"quality_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("saved", out)


if __name__ == "__main__":
    main()


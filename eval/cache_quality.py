"""Measure semantic-cache correctness on labelled prompt pairs.

For each pair: store answer for prompt A, then look up prompt B. A *hit* when the labels say the intents differ
is a FALSE POSITIVE (the user would receive a wrong answer) -- the failure that matters. Also reports an ablation
without the lexical guard and a threshold sweep.

  python -m eval.cache_quality --embedder hash
  python -m eval.cache_quality --embedder fastembed --model sentence-transformers/all-MiniLM-L6-v2   # real model
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from gateway.cache import SemanticCache
from gateway.embedder import make_embedder


class _ConstEmbedder:
    """Worst-case embedder: says every prompt is identical. Isolates what the lexical guard alone catches."""
    dim = 8

    async def embed(self, text: str):
        import numpy as np

        v = np.ones(self.dim, dtype=np.float32)
        return v / np.linalg.norm(v)


DATA = Path(__file__).resolve().parent.parent / "data" / "paraphrase_pairs.jsonl"


def load(path: Path = DATA) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def evaluate(pairs: list[dict], embedder, threshold: float, guard: bool) -> dict:
    tp = fp = fn = tn = 0
    wrong: list[dict] = []
    for i, p in enumerate(pairs):
        sc = SemanticCache(embedder, threshold, ttl_s=3600, max_entries=10, use_guard=guard)
        r = await sc.lookup("p", p["a"])
        await sc.add("p", r.embedding, p["a"], {"id": i})
        hit = (await sc.lookup("p", p["b"])).entry is not None
        if hit and p["same"]:
            tp += 1
        elif hit and not p["same"]:
            fp += 1
            wrong.append(p)
        elif not hit and p["same"]:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if tp + fp else 1.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": threshold, "guard": guard, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "false_positive_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0, "false_positives": wrong}


async def main_async(embedder_kind: str, model: str, threshold: float, sweep: bool, data: str | None = None) -> dict:
    pairs = load(Path(data) if data else DATA)
    emb = make_embedder(embedder_kind, model)
    out = {"embedder": embedder_kind, "pairs": len(pairs),
           "with_guard": await evaluate(pairs, emb, threshold, True),
           "without_guard": await evaluate(pairs, emb, threshold, False),
           "guard_only": await evaluate(pairs, _ConstEmbedder(), 0.5, True)}
    if sweep:
        rows = []
        for t in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98):
            r = await evaluate(pairs, emb, t, True)
            rows.append({k: r[k] for k in ("threshold", "precision", "recall", "false_positive_rate", "fp", "fn")})
        out["sweep_with_guard"] = rows
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", default="hash", choices=["hash", "fastembed"])
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--threshold", type=float, default=0.90)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--data", default=None, help="labelled pairs file, e.g. data/heldout_pairs.jsonl")
    a = ap.parse_args()
    res = asyncio.run(main_async(a.embedder, a.model, a.threshold, a.sweep, a.data))
    if a.json:
        print(json.dumps(res, indent=2))
        return
    for k in ("with_guard", "without_guard", "guard_only"):
        r = res[k]
        print(f"[{k:13}] thr={r['threshold']} precision={r['precision']:.3f} recall={r['recall']:.3f} "
              f"FPR={r['false_positive_rate']:.3f} (fp={r['fp']} fn={r['fn']})")
    for p in res["with_guard"]["false_positives"]:
        print("  FALSE POSITIVE:", p["a"], "|", p["b"])
    print("guard-only (embedder says everything is identical) -- negatives the guard still blocks:",
          f"{1 - res['guard_only']['false_positive_rate']:.0%}; paraphrases wrongly blocked: {res['guard_only']['fn']}/{res['guard_only']['tp'] + res['guard_only']['fn']}")
    for p in res["guard_only"]["false_positives"]:
        print("  not caught by guard:", p["a"], "|", p["b"])
    for row in res.get("sweep_with_guard", []):
        print("  sweep", row)


if __name__ == "__main__":
    main()

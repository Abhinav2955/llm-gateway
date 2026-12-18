"""Run the eval suites and enforce eval/thresholds.yaml. Exit code 1 blocks the PR.
  python -m eval.gate                 # run + check
  python -m eval.gate --update-baseline
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

from . import cache_quality, gateway_e2e

HERE = Path(__file__).parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-baseline", action="store_true")
    a = ap.parse_args()
    th = yaml.safe_load((HERE / "thresholds.yaml").read_text())
    cq = asyncio.run(cache_quality.main_async("hash", "", 0.90, sweep=False))
    e2e = asyncio.run(gateway_e2e.run())
    res = {"cache_quality": {k: {kk: vv for kk, vv in v.items() if kk != "false_positives"} for k, v in cq.items() if isinstance(v, dict)}, "e2e": e2e}
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "latest.json").write_text(json.dumps(res, indent=2))

    g = cq["guard_only"]
    negs = g["fp"] + g["tn"]
    checks = [
        ("cache FPR (hash, guard on)", cq["with_guard"]["false_positive_rate"], "<=", th["cache_quality"]["hash_embedder_false_positive_rate_max"]),
        ("guard-only negatives blocked", g["tn"] / negs, ">=", th["cache_quality"]["guard_only_negatives_blocked_min"]),
        ("guard-only paraphrases blocked", g["fn"], "<=", th["cache_quality"]["guard_only_paraphrases_blocked_max"]),
        ("gateway overhead p95 (ms)", e2e["overhead"]["overhead_p95_ms"], "<=", th["e2e"]["overhead_p95_ms_max"]),
        ("cache hit rate (skewed workload)", e2e["cache"]["hit_rate"], ">=", th["e2e"]["cache_hit_rate_min"]),
        ("success rate w/ 40% flaky primary", e2e["resilience"]["gateway_success_rate"], ">=", th["e2e"]["resilience_success_rate_min"]),
        ("hedged p95 vs 1500ms tail (ms)", e2e["hedge"]["p95_ms"], "<=", th["e2e"]["hedge_p95_ms_max"]),
        ("cascade valid-answer rate", e2e["cascade"]["valid_answer_rate"], ">=", th["e2e"]["cascade_valid_answer_rate_min"]),
        ("singleflight upstream calls (50 concurrent)", e2e["singleflight"]["upstream_calls"], "<=", th["e2e"]["singleflight_upstream_calls_max"]),
        ("adaptive: simple prompts -> small model", e2e["adaptive"]["simple_to_small_rate"], ">=", th["e2e"]["adaptive_simple_to_small_rate_min"]),
        ("adaptive: complex prompts -> large model", e2e["adaptive"]["complex_to_large_rate"], ">=", th["e2e"]["adaptive_complex_to_large_rate_min"]),
        ("adaptive: cost vs always-large", e2e["adaptive"]["cost_vs_always_large"], "<=", th["e2e"]["adaptive_cost_vs_always_large_max"]),
        ("verifier: inconsistent small model escalated", e2e["verifier"]["inconsistent_model_escalated_rate"], ">=", th["e2e"]["verifier_inconsistent_escalated_rate_min"]),
        ("verifier: consistent small model kept", e2e["verifier"]["consistent_model_escalated_rate"], "<=", th["e2e"]["verifier_consistent_escalated_rate_max"]),
        ("verifier: cost multiplier (billed samples)", e2e["verifier"]["verification_cost_multiplier"], "<=", th["e2e"]["verifier_cost_multiplier_max"]),
    ]
    base_path = HERE / "baseline.json"
    if base_path.exists() and not a.update_baseline:
        base = json.loads(base_path.read_text())
        b = base["e2e"]["overhead"]["overhead_p95_ms"]
        checks.append(("overhead p95 vs baseline (rel)", (e2e["overhead"]["overhead_p95_ms"] - b) / max(b, 0.5), "<=", th["regression"]["overhead_p95_ms_rel_max"]))
    if a.update_baseline:
        base_path.write_text(json.dumps(res, indent=2))
        print("baseline updated")

    failed = 0
    print(f"{'check':46} {'value':>10}   threshold")
    for name, val, op, lim in checks:
        ok = val <= lim if op == "<=" else val >= lim
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:40} {val:>10.4g}   {op} {lim}")
    print("\nGATE:", "FAILED" if failed else "passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

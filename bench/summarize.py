import csv
import sys
from pathlib import Path

rows = []
for name, path in (a.split("=", 1) for a in sys.argv[1:]):
    p = Path(path + "_stats.csv")
    if not p.exists():
        continue
    agg = [r for r in csv.DictReader(p.open()) if r["Name"] == "Aggregated"][0]
    rows.append((name, int(agg["Request Count"]), int(agg["Failure Count"]), float(agg["Requests/s"]),
                 float(agg["50%"]), float(agg["95%"]), float(agg["99%"])))
print("| target | requests | failures | req/s | p50 ms | p95 ms | p99 ms |\n|---|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.0f} | {r[4]:.0f} | {r[5]:.0f} | {r[6]:.0f} |")

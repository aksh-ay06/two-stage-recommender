"""Closed-loop load test at increasing concurrency; writes results/load_test.json and a Markdown table.

    uvicorn serving.app:app --port 8000 --workers 2      # in another shell (or docker compose up)
    python loadtest/run.py --host http://localhost:8000 --levels 1 4 16 32 --duration 45
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_level(host: str, users: int, duration: int) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        prefix = str(Path(tmp) / "stats")
        subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest" / "locustfile.py"),
                        "--headless", "--host", host, "-u", str(users), "-r", str(users),
                        "-t", f"{duration}s", "--csv", prefix, "--only-summary"],
                       check=True, capture_output=True)
        rows = list(csv.DictReader(open(prefix + "_stats.csv")))
    row = next(r for r in rows if r["Name"] == "Aggregated")
    return {"concurrency": users, "requests": int(row["Request Count"]), "failures": int(row["Failure Count"]),
            "rps": float(row["Requests/s"]),
            **{f"p{p}_ms": float(row[f"{p}%"]) for p in (50, 95, 99)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4, 16, 32])
    ap.add_argument("--duration", type=int, default=45)
    ap.add_argument("--label", default="local uvicorn, 2 workers")
    args = ap.parse_args()
    health = json.load(urllib.request.urlopen(f"{args.host}/healthz"))
    for _ in range(50):  # warm-up
        urllib.request.urlopen(f"{args.host}/recommend/1?n=10").read()

    results = []
    for u in args.levels:
        r = run_level(args.host, u, args.duration)
        results.append(r)
        print(f"concurrency={u:>3}  rps={r['rps']:7.1f}  p50={r['p50_ms']:6.0f}ms  "
              f"p95={r['p95_ms']:6.0f}ms  p99={r['p99_ms']:6.0f}ms  failures={r['failures']}")

    out = {"setup": args.label, "machine": f"{platform.system()} {platform.machine()}, {platform.processor()}",
           "model_run": health["run"], "duration_s": args.duration, "results": results}
    (ROOT / "results" / "load_test.json").write_text(json.dumps(out, indent=2))
    lines = ["| Concurrency | Requests/s | p50 (ms) | p95 (ms) | p99 (ms) | Failures |",
             "|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['concurrency']} | {r['rps']:.0f} | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} | {r['p99_ms']:.0f} | "
              f"{r['failures']} |" for r in results]
    (ROOT / "results" / "load_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

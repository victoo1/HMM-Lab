"""Measure cold startup and warm end-to-end API timings (SPEC.md section 10).

    python scripts/benchmark.py --out docs/benchmark.json

Starts its own uvicorn process on --port, times process start -> first healthy
response (cold), then times each request end to end over HTTP (warm, median of
--repeats after one warm-up call).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
PRESET = {"p_init1": 0.5, "switch01": 0.1, "switch10": 0.1, "emit1_s0": 0.2, "emit1_s1": 0.8}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "benchmark.json")
    args = ap.parse_args(argv)
    base = f"http://127.0.0.1:{args.port}"

    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", str(args.port), "--log-level", "warning"],
                            cwd=ROOT)
    try:
        cold = None
        with httpx.Client(timeout=120) as c:
            for _ in range(600):
                try:
                    if c.get(f"{base}/api/health").status_code == 200:
                        cold = time.perf_counter() - t0
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.05)
            if cold is None:
                raise SystemExit("server did not become healthy")
            sim500 = c.post(f"{base}/api/simulate", json={"params": {**PRESET, "switch01": 0.05, "switch10": 0.1, "emit1_s0": 0.15, "emit1_s1": 0.85}, "T": 500, "seed": 615}).json()
            cov = c.post(f"{base}/api/covariate/fit", json={"T": 500, "separation": "high", "seed": 615}).json()
            cases = {
                "preset inference (T=5)": ("POST", "/api/inference", {"params": PRESET, "obs": [0, 1, 1, 1, 1]}),
                "simulate + inference payload (T=30)": ("POST", "/api/inference", {"params": PRESET, "obs": [0, 1] * 15}),
                "stability (T=5000)": ("POST", "/api/stability", {"params": PRESET, "T": 5000, "seed": 615}),
                "EM fit (T=500, 3 starts, max_iter 200, tol 1e-6)": ("POST", "/api/em/fit", {"obs": sim500["obs"], "K": 2, "n_starts": 3, "max_iter": 200, "tol": 1e-6, "seed": 0}),
                "covariate fit (T=100, high)": ("POST", "/api/covariate/fit", {"T": 100, "separation": "high", "seed": 615}),
                "covariate fit (T=500, high)": ("POST", "/api/covariate/fit", {"T": 500, "separation": "high", "seed": 615}),
                "covariate fit (T=500, low)": ("POST", "/api/covariate/fit", {"T": 500, "separation": "low", "seed": 615}),
                "slice 15x15 (T=500)": ("POST", "/api/optimization/slice", {"x": cov["x"], "obs": cov["obs"], "separation": "high", "theta": cov["fit"]["theta"], "pair": [0, 1], "n": 15, "span": 2}),
                "slice 31x31 (T=500, server max)": ("POST", "/api/optimization/slice", {"x": cov["x"], "obs": cov["obs"], "separation": "high", "theta": cov["fit"]["theta"], "pair": [0, 1], "n": 31, "span": 2}),
                "study results (GET)": ("GET", "/api/study", None),
                "weather precomputed fit (GET)": ("GET", "/api/applications/weather", None),
                "weather refit, one year (2024)": ("POST", "/api/applications/weather/fit", {"start": "2024-01-01", "end": "2024-12-31"}),
            }
            results = {}
            for name, (method, path, body) in cases.items():
                times = []
                for k in range(args.repeats + 1):
                    t = time.perf_counter()
                    r = c.request(method, f"{base}{path}", json=body)
                    dt = time.perf_counter() - t
                    if r.status_code != 200:
                        raise SystemExit(f"{name}: HTTP {r.status_code} {r.text[:200]}")
                    if k > 0:  # first call is warm-up
                        times.append(dt)
                results[name] = {"median_s": round(statistics.median(times), 4), "max_s": round(max(times), 4), "n": len(times),
                                 "response_kb": round(len(r.content) / 1024, 1)}
                print(f"{name:55s} median {statistics.median(times):7.3f} s  ({len(r.content) / 1024:.0f} KB)", flush=True)
            t = time.perf_counter()
            r = c.post(f"{base}/api/applications/weather/fit", json={})
            full_refit = time.perf_counter() - t
            print(f"{'weather refit, full decade (single run)':55s} {full_refit:7.3f} s", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=10)

    out = {
        "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
                        "cpu_count": os.cpu_count(), "server": "uvicorn, 1 process, local loopback"},
        "cold_start_to_healthy_s": round(cold, 3),
        "warm": results,
        "weather_full_decade_refit_single_run_s": round(full_refit, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"cold start to healthy: {cold:.2f} s; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Summarize Monte Carlo records into summary.json and records.csv.

    python experiments/summarize.py data/monte_carlo/full
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hmmlab.covariate import THETA_NAMES  # noqa: E402
from hmmlab.study import summarize  # noqa: E402


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "data/monte_carlo/full")
    records = [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    records.sort(key=lambda r: (r["scenario_index"], r["replicate"]))
    summary = summarize(records)
    (out / "summary.json").write_text(json.dumps({"n_records": len(records), "scenarios": summary}, indent=2), encoding="utf-8")

    with (out / "records.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["scenario", "T", "separation", "replicate", "status", *THETA_NAMES, "loglik",
                    "loglik_truth", "boundary", "boundary_params", "runtime_s", "error"])
        for r in records:
            th = r["theta"] or [None] * 4
            w.writerow([r["scenario"], r["T"], r["separation"], r["replicate"], r["status"], *th, r["loglik"],
                        r["loglik_truth"], r["boundary"], ";".join(r["boundary_params"]), round(r["runtime_s"], 4),
                        r["error"] or ""])
    for sid, s in summary.items():
        print(f"{sid}: {s['succeeded']}/{s['attempted']} converged, {s['boundary_hits']} boundary hits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

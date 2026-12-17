"""Run the 2x2 covariate-HMM parameter-recovery study (SPEC.md section 8).

Full study (100 replicates per scenario, 400 fits):
    python experiments/run_monte_carlo.py --reps 100 --workers 8 --out data/monte_carlo/full

Pilot:
    python experiments/run_monte_carlo.py --reps 10 --out data/monte_carlo/pilot

Output: <out>/records.jsonl (one line per attempted fit, appended as fits finish) and
<out>/metadata.json. Re-running with the same --out resumes: replicates already in
records.jsonl are skipped. Then run experiments/summarize.py.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from hmmlab import covariate  # noqa: E402
from hmmlab.study import MASTER_SEED, SCENARIOS, run_replicate  # noqa: E402


def load_done(path: Path) -> set[tuple[int, int]]:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["scenario_index"], r["replicate"]))
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=100, help="replicates per scenario (default 100)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, default=Path("data/monte_carlo/full"))
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rec_path = args.out / "records.jsonl"
    done = load_done(rec_path)
    todo = [(s, r) for s in range(len(SCENARIOS)) for r in range(args.reps) if (s, r) not in done]

    meta_path = args.out / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"runs": []}
    run_info = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "reps_per_scenario": args.reps,
        "workers": args.workers,
        "already_done": len(done),
        "to_run": len(todo),
    }
    meta.update(
        master_seed=args.seed,
        scenarios=list(SCENARIOS),
        truth=dict(zip(covariate.THETA_NAMES, covariate.DEFAULT_TRUTH.tolist())),
        pi=covariate.DEFAULT_PI.tolist(),
        emission_y1=covariate.EMISSION_Y1,
        optimizer={"method": "L-BFGS-B", "bounds": covariate.BOUNDS, "starts": covariate.STARTS,
                   "maxiter": covariate.MAXITER, "ftol": covariate.FTOL, "gtol": covariate.GTOL,
                   "boundary_tol": covariate.BOUNDARY_TOL, "gradient": "analytic (Forward-Backward)"},
        seeding="numpy SeedSequence(master_seed, spawn_key=(scenario_index, replicate))",
        environment={"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "platform": platform.platform(), "cpu_count": os.cpu_count()},
    )
    print(f"{len(done)} records present, {len(todo)} to run with {args.workers} workers", flush=True)

    t0 = time.perf_counter()
    n = 0
    with rec_path.open("a", encoding="utf-8") as fh:
        if args.workers <= 1:
            results = (run_replicate(s, r, args.seed) for s, r in todo)
            for rec in results:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(run_replicate, s, r, args.seed) for s, r in todo]
                for fut in as_completed(futs):
                    rec = fut.result()
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    n += 1
                    if n % 20 == 0 or n == len(todo):
                        print(f"{n}/{len(todo)} done, {time.perf_counter() - t0:.1f}s elapsed", flush=True)

    run_info["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_info["wall_clock_s"] = round(time.perf_counter() - t0, 2)
    meta["runs"].append(run_info)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {n} records to {rec_path} in {run_info['wall_clock_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

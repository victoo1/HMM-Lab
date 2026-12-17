"""Optional, local-only market example (not bundled, not deployed).

    python scripts/fetch_market.py [--series SP500]

Downloads a daily index series from FRED (https://fred.stlouisfed.org) into
data/applications/local/ (gitignored). FRED republishes vendor index data whose terms
do not permit redistribution, so the file is not committed and the web app does not
use it. The script applies the SPEC section 9 pipeline with the shared engine: sort
dates, drop non-trading days (missing values), validate prices, compute daily returns,
encode positive (1) versus nonpositive (0) returns, fit a two-state HMM by EM and
print the estimates. States are labelled by P(positive return), not as bull/bear truth.

Limitations (kept deliberately out of the app; the NOAA Ann Arbor precipitation case is
the primary real-data application):
- Not reproducible from the repository: the series is downloaded at run time, FRED serves
  only a recent window for licensed index series, so the sample depends on the
  retrieval date. No data file, checksum or test fixture is committed.
- Requires network access and FRED's public graph CSV endpoint, which is not a
  versioned API.
- Not covered by the test suite or CI; only the shared engine it calls is tested.
- In its single recorded run (2026-12-16, SP500, 2511 daily returns) EM stopped at
  max_iter = 1000 without meeting tol = 1e-4 (status "max_iter"). Such estimates are not
  converged and should not be reported as results.
- Returns are computed between consecutive available prices, so a return after a
  market holiday spans several calendar days; the 0/1 sign encoding discards magnitude
  and volatility, which most market regime models use.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hmmlab.application import expected_duration  # noqa: E402
from hmmlab.em import fit_em  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", default="SP500")
    args = ap.parse_args(argv)
    out_dir = ROOT / "data" / "applications" / "local"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.series}.csv"
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={args.series}"
    urllib.request.urlretrieve(url, path)
    d = pd.read_csv(path)
    d.columns = ["date", "price"]
    d["date"] = pd.to_datetime(d["date"])
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    d = d.sort_values("date").dropna()
    if d["date"].duplicated().any() or (d["price"] <= 0).any():
        raise SystemExit("invalid prices or duplicate dates")
    ret = d["price"].pct_change().iloc[1:]
    y = (ret.to_numpy() > 0).astype(int)
    res = fit_em(y, K=2, M=2, n_starts=3, max_iter=1000, tol=1e-4, seed=0)
    best = res.best.final
    order = np.argsort(np.asarray(best["B"])[:, 1])
    A = np.asarray(best["A"])[np.ix_(order, order)]
    B = np.asarray(best["B"])[order]
    print(f"{args.series}: {len(y)} returns, {d['date'].iloc[0].date()} to {d['date'].iloc[-1].date()}, retrieved {date.today()}")
    print(f"EM status {res.status}, loglik {res.best.final_loglik:.3f}")
    if res.status != "converged":
        print("WARNING: EM did not converge; the estimates below are not a reportable result.")
    for k in range(2):
        print(f"state {k}: P(positive return) = {B[k, 1]:.3f}, stay = {A[k, k]:.3f}, expected duration = {expected_duration(A[k, k])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Real-data application (SPEC.md section 9): daily precipitation regimes.

Pipeline: load the bundled GHCN-Daily snapshot, sort and validate dates and values,
encode each day as wet (1, precipitation > threshold) or dry (0), fit a categorical
two-state HMM with the shared EM engine, then decode with the shared Viterbi and
Forward-Backward code. States are labelled by their estimated wet-day probability;
these labels are model interpretations, not verified ground truth.

An optional market dataset can be fetched locally with scripts/fetch_market.py; it is
not bundled because the index vendor does not permit redistribution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .em import fit_em, model_from_params
from .inference import infer_all

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "applications"
WEATHER_CSV = DATA / "ann_arbor_precip.csv"
DEFAULT_FIT_JSON = DATA / "ann_arbor_precip.default_fit.json"
DEFAULT_FIT_ARGS = {"K": 2, "n_starts": 3, "max_iter": 1000, "tol": 1e-4, "seed": 0, "threshold_mm": 0.0,
                    "start": None, "end": None}


def load_weather(path: Path = WEATHER_CSV) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"mflag": str, "qflag": str, "sflag": str}, keep_default_na=False)
    d["date"] = pd.to_datetime(d["date"], format="%Y-%m-%d")
    d = d.sort_values("date").reset_index(drop=True)
    if d["date"].duplicated().any():
        raise ValueError("duplicate dates")
    if not np.all(np.isfinite(d["prcp_mm"])) or (d["prcp_mm"] < 0).any():
        raise ValueError("precipitation must be finite and nonnegative")
    gaps = d["date"].diff().dt.days.iloc[1:]
    if (gaps != 1).any():
        raise ValueError("daily series has missing days")
    return d


def encode(d: pd.DataFrame, threshold_mm: float = 0.0, start=None, end=None):
    if start:
        d = d[d["date"] >= pd.Timestamp(start)]
    if end:
        d = d[d["date"] <= pd.Timestamp(end)]
    if len(d) < 2:
        raise ValueError("selected date range must contain at least two days")
    y = (d["prcp_mm"].to_numpy() > threshold_mm).astype(int)
    return d.reset_index(drop=True), y


def expected_duration(a_ii: float):
    """Expected sojourn 1 / (1 - A_ii); None (infinite) for an absorbing state."""
    return None if a_ii >= 1.0 else 1.0 / (1.0 - a_ii)


def fit_application(K=2, n_starts=3, max_iter=1000, tol=1e-4, seed=0, threshold_mm=0.0, start=None, end=None):
    d, y = encode(load_weather(), threshold_mm, start, end)
    res = fit_em(y, K=K, M=2, n_starts=n_starts, max_iter=max_iter, tol=tol, seed=seed)
    if res.best is None:
        raise ValueError("all EM starts failed")
    best = res.best.final
    # Order states by estimated wet-day probability (ascending): label 0 = driest regime.
    order = np.argsort(np.asarray(best["B"])[:, 1], kind="stable")
    pi = np.asarray(best["pi"])[order]
    A = np.asarray(best["A"])[np.ix_(order, order)]
    B = np.asarray(best["B"])[order]
    params = {"pi": pi.tolist(), "A": A.tolist(), "B": B.tolist()}
    inf = infer_all(model_from_params(params), y)
    return {
        "dates": d["date"].dt.strftime("%Y-%m-%d").tolist(),
        "prcp_mm": d["prcp_mm"].round(1).tolist(),
        "obs": y.tolist(),
        "threshold_mm": threshold_mm,
        "n_days": int(len(y)),
        "wet_fraction": float(y.mean()),
        "fit": {
            "status": res.status,
            "best_start": res.best_start,
            "loglik": res.best.final_loglik,
            "iterations": len(res.best.loglik) - 1,
            "message": res.best.message,
            "starts": [{"status": s.status, "final_loglik": s.final_loglik if math.isfinite(s.final_loglik) else None,
                        "iterations": len(s.loglik) - 1, "loglik": s.loglik,
                        "decreases": s.decreases} for s in res.starts],
            "settings": {"K": K, "n_starts": n_starts, "max_iter": max_iter, "tol": tol, "seed": seed},
        },
        "params": params,
        "state_order": "states sorted by estimated P(wet); state 0 has the lowest wet-day probability",
        "expected_duration_days": [expected_duration(A[i, i]) for i in range(K)],
        "smoothed": inf["smoothing"].smoothed.tolist(),
        "viterbi": inf["viterbi"].path.tolist() if inf["viterbi"].path is not None else None,
        "filtered": inf["forward"].filtered.tolist(),
    }


def default_fit(refresh: bool = False) -> dict:
    """Precomputed default fit (deterministic); recomputed if missing or on request."""
    if DEFAULT_FIT_JSON.exists() and not refresh:
        return json.loads(DEFAULT_FIT_JSON.read_text(encoding="utf-8"))
    out = fit_application(**DEFAULT_FIT_ARGS)
    DEFAULT_FIT_JSON.write_text(json.dumps(out), encoding="utf-8")
    return out


def provenance() -> dict:
    return json.loads(WEATHER_CSV.with_suffix(".provenance.json").read_text(encoding="utf-8"))

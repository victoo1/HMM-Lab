"""Monte Carlo parameter-recovery study for the covariate HMM (SPEC.md section 8).

Seeding: replicate r of scenario s uses ``SeedSequence(615, spawn_key=(s, r))``, an
independent deterministic stream that does not depend on worker count or run order.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .covariate import DEFAULT_PI, DEFAULT_TRUTH, THETA_NAMES, Objective, fit_covariate, simulate_covariate

MASTER_SEED = 615
SCENARIOS = (
    {"id": "T100_low", "T": 100, "separation": "low"},
    {"id": "T100_high", "T": 100, "separation": "high"},
    {"id": "T500_low", "T": 500, "separation": "low"},
    {"id": "T500_high", "T": 500, "separation": "high"},
)


def replicate_seed(scenario_index: int, replicate: int, master: int = MASTER_SEED) -> np.random.SeedSequence:
    return np.random.SeedSequence(master, spawn_key=(scenario_index, replicate))


def run_replicate(scenario_index: int, replicate: int, master: int = MASTER_SEED) -> dict:
    """Simulate one data set and fit it. Never raises: errors become failed records."""
    sc = SCENARIOS[scenario_index]
    t0 = time.perf_counter()
    rec = {
        "scenario": sc["id"],
        "scenario_index": scenario_index,
        "T": sc["T"],
        "separation": sc["separation"],
        "replicate": replicate,
        "seed": {"master": master, "spawn_key": [scenario_index, replicate]},
    }
    try:
        x, _states, y = simulate_covariate(sc["T"], replicate_seed(scenario_index, replicate, master),
                                           DEFAULT_TRUTH, DEFAULT_PI, sc["separation"])
        fit = fit_covariate(x, y, separation=sc["separation"])  # states and truth are not passed
        rec.update(
            status=fit.status,
            theta=fit.theta,
            loglik=fit.loglik,
            boundary=fit.boundary,
            boundary_params=fit.boundary_params,
            best_start=fit.best_start,
            starts=[{"converged": s.converged, "nll": s.nll if math.isfinite(s.nll) else None,
                     "n_iter": s.n_iter, "message": s.message} for s in fit.starts],
            # Evaluation only, computed after fitting: log likelihood at the true theta.
            loglik_truth=-Objective(x, y, separation=sc["separation"]).nll(DEFAULT_TRUTH),
            error=None,
        )
    except Exception as err:  # recorded, never discarded
        rec.update(status="failed", theta=None, loglik=None, boundary=False, boundary_params=[],
                   best_start=None, starts=[], loglik_truth=None, error=f"{type(err).__name__}: {err}")
    rec["runtime_s"] = time.perf_counter() - t0
    return rec


def _num(v):
    return None if v is None or not math.isfinite(v) else float(v)


def summarize(records: list[dict], truth=DEFAULT_TRUTH) -> dict:
    """Per-scenario summaries. Bias/RMSE use successful fits (boundary hits included)."""
    out = {}
    for sc in SCENARIOS:
        recs = [r for r in records if r["scenario"] == sc["id"]]
        ok = [r for r in recs if r["status"] == "converged"]
        n_att, n_ok = len(recs), len(ok)
        n_bnd = sum(1 for r in ok if r["boundary"])
        coef = {}
        if n_ok:
            th = np.array([r["theta"] for r in ok])
            err = th - np.asarray(truth)
            for k, name in enumerate(THETA_NAMES):
                coef[name] = {
                    "truth": float(truth[k]),
                    "mean": float(th[:, k].mean()),
                    "median": float(np.median(th[:, k])),
                    "sd": _num(float(th[:, k].std(ddof=1))) if n_ok > 1 else None,
                    "bias": float(err[:, k].mean()),
                    "rmse": float(np.sqrt((err[:, k] ** 2).mean())),
                }
        else:
            coef = {name: {"truth": float(truth[k]), "mean": None, "median": None, "sd": None,
                           "bias": None, "rmse": None} for k, name in enumerate(THETA_NAMES)}
        rt = [r["runtime_s"] for r in recs]
        out[sc["id"]] = {
            **sc,
            "attempted": n_att,
            "succeeded": n_ok,
            "failed": n_att - n_ok,
            "failure_rate": (n_att - n_ok) / n_att if n_att else None,
            "boundary_hits": n_bnd,
            "boundary_rate_among_successes": n_bnd / n_ok if n_ok else None,
            "coefficients": coef,
            "runtime_s": {"mean": float(np.mean(rt)), "max": float(np.max(rt)), "total": float(np.sum(rt))} if rt else None,
        }
    return out

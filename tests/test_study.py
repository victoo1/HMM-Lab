"""Monte Carlo seeding, record structure and summaries (including failed fits)."""

import json
from pathlib import Path

import numpy as np
import pytest

from hmmlab.covariate import DEFAULT_TRUTH, THETA_NAMES
from hmmlab.study import SCENARIOS, replicate_seed, run_replicate, summarize

ROOT = Path(__file__).resolve().parents[1]


def test_replicate_is_deterministic_and_streams_differ():
    a = run_replicate(0, 3)
    b = run_replicate(0, 3)
    assert a["theta"] == b["theta"] and a["loglik"] == b["loglik"]
    s1 = np.random.default_rng(replicate_seed(0, 3)).random(5)
    s2 = np.random.default_rng(replicate_seed(1, 3)).random(5)
    s3 = np.random.default_rng(replicate_seed(0, 4)).random(5)
    assert not np.allclose(s1, s2) and not np.allclose(s1, s3)


def test_record_fields():
    r = run_replicate(1, 0)
    for key in ("scenario", "T", "separation", "replicate", "seed", "status", "theta", "loglik",
                "boundary", "boundary_params", "runtime_s", "starts"):
        assert key in r
    assert r["seed"] == {"master": 615, "spawn_key": [1, 0]}
    json.dumps(r)  # JSON-serializable


def _rec(sid, status, theta=None, boundary=False):
    sc = next(s for s in SCENARIOS if s["id"] == sid)
    return {"scenario": sid, "T": sc["T"], "separation": sc["separation"], "status": status,
            "theta": theta, "boundary": boundary, "runtime_s": 0.1}


def test_summary_denominators_include_failures():
    t = DEFAULT_TRUTH
    recs = [
        _rec("T100_low", "converged", (t + 1).tolist()),
        _rec("T100_low", "converged", (t - 1).tolist(), boundary=True),
        _rec("T100_low", "failed"),
        _rec("T100_high", "failed"),
    ]
    s = summarize(recs)
    lo = s["T100_low"]
    assert lo["attempted"] == 3 and lo["succeeded"] == 2 and lo["failed"] == 1
    assert lo["failure_rate"] == pytest.approx(1 / 3)
    assert lo["boundary_rate_among_successes"] == pytest.approx(0.5)
    for name in THETA_NAMES:
        assert lo["coefficients"][name]["bias"] == pytest.approx(0.0)
        assert lo["coefficients"][name]["rmse"] == pytest.approx(1.0)
    hi = s["T100_high"]
    assert hi["succeeded"] == 0 and hi["failure_rate"] == 1.0
    assert hi["boundary_rate_among_successes"] is None
    assert all(c["bias"] is None and c["rmse"] is None for c in hi["coefficients"].values())
    assert s["T500_low"]["attempted"] == 0 and s["T500_low"]["failure_rate"] is None


def test_committed_study_files_are_consistent():
    """The committed full study has one record per attempted fit and matches its summary."""
    out = ROOT / "data" / "monte_carlo" / "full"
    if not (out / "records.jsonl").exists():
        pytest.skip("full study not present")
    recs = [json.loads(line) for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = {(r["scenario_index"], r["replicate"]) for r in recs}
    assert len(keys) == len(recs)  # no duplicates
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_records"] == len(recs)
    fresh = summarize(recs)
    for sid, s in summary["scenarios"].items():
        assert s["attempted"] == fresh[sid]["attempted"]
        assert s["succeeded"] == fresh[sid]["succeeded"]
    # spot-check reproducibility of one committed record
    r0 = next(r for r in recs if r["scenario_index"] == 2 and r["replicate"] == 0)
    again = run_replicate(2, 0)
    np.testing.assert_allclose(again["theta"], r0["theta"], rtol=1e-8)

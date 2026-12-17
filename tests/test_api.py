"""API contract: schemas, JSON safety, structured errors, request IDs, SPA fallback."""

import json
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from hmmlab import PRESET_MODEL, PRESET_OBS, forward
from hmmlab.application import DEFAULT_FIT_ARGS, fit_application

client = TestClient(app)
PRESET = {"p_init1": 0.5, "switch01": 0.1, "switch10": 0.1, "emit1_s0": 0.2, "emit1_s1": 0.8}


def strict_json(resp):
    """Parse rejecting NaN/Infinity tokens (invalid JSON)."""
    def bad(tok):
        raise AssertionError(f"non-standard JSON token {tok}")
    return json.loads(resp.text, parse_constant=bad)


def test_health_and_request_id_echo():
    r = client.get("/api/health", headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["request_id"] == "abc123"
    assert r.headers["x-request-id"] == "abc123"


def test_preset_inference_matches_engine():
    r = client.post("/api/inference", json={"params": PRESET, "obs": PRESET_OBS.tolist()})
    assert r.status_code == 200
    body = strict_json(r)
    trace = forward(PRESET_MODEL, PRESET_OBS)
    assert body["loglik"] == pytest.approx(trace.loglik)
    assert body["forward"]["filtered"][0][0] == pytest.approx(0.8)
    assert body["possible"] and body["smoothing"]["defined"]
    assert len(body["viterbi"]["path"]) == 5
    assert body["viterbi"]["pointers"][0] == [-1, -1]


def test_impossible_sequence_is_json_safe_with_status():
    params = {"p_init1": 0.0, "switch01": 0.0, "switch10": 1.0, "emit1_s0": 0.0, "emit1_s1": 1.0}
    r = client.post("/api/inference", json={"params": params, "obs": [0, 0, 1, 0]})
    assert r.status_code == 200
    body = strict_json(r)
    assert body["possible"] is False and body["loglik"] is None
    assert body["smoothing"]["defined"] is False
    assert body["viterbi"]["path"] is None
    assert body["forward"]["filtered_defined"] == [True, True, False, False]
    assert body["forward"]["log_alpha"][2] == [None, None]


@pytest.mark.parametrize(
    "payload,field",
    [
        ({"params": PRESET, "obs": [0, 2]}, "obs"),
        ({"params": {**PRESET, "switch01": 1.5}, "obs": [0]}, "switch01"),
        ({"params": PRESET, "obs": []}, "obs"),
        ({"params": PRESET, "obs": [0, 1], "bogus": 1}, "bogus"),
    ],
)
def test_validation_errors_are_structured(payload, field):
    r = client.post("/api/inference", json=payload, headers={"x-request-id": "r1"})
    assert r.status_code == 422
    body = r.json()
    assert body["request_id"] == "r1"
    assert body["error"]["code"] == "validation_error"
    assert any(field in "/".join(f["loc"]) or field in f["msg"] for f in body["error"]["fields"])


def test_covariate_inference_and_length_mismatch():
    x = [0.3, -1.2, 0.8, 0.1]
    r = client.post("/api/inference", json={"params": PRESET, "obs": [0, 1, 1, 0],
                                              "covariate": {"x": x, "theta": [-1, 0.8, -0.8, -0.6]}})
    assert r.status_code == 200
    q01 = 1 / (1 + math.exp(-(-1 + 0.8 * 0.3)))
    assert math.exp(r.json()["log_A"][0][0][1]) == pytest.approx(q01)
    r = client.post("/api/inference", json={"params": PRESET, "obs": [0, 1],
                                              "covariate": {"x": [0.1], "theta": [0, 0, 0, 0]}})
    assert r.status_code == 422


def test_unknown_api_route_is_json_404_not_spa():
    r = client.get("/api/does-not-exist")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"
    r = client.post("/api/nope", json={})
    assert r.status_code == 404 and r.headers["content-type"].startswith("application/json")


def test_simulate_reproducible():
    a = client.post("/api/simulate", json={"params": PRESET, "T": 12, "seed": 615}).json()
    b = client.post("/api/simulate", json={"params": PRESET, "T": 12, "seed": 615}).json()
    assert a["obs"] == b["obs"] and a["states"] == b["states"] and len(a["obs"]) == 12
    assert client.post("/api/simulate", json={"T": 0}).status_code == 422


def test_stability_endpoint_reports_underflow_and_impossible():
    r = strict_json(client.post("/api/stability", json={"params": PRESET, "T": 5000, "seed": 615}))
    assert r["first_underflow_t"] == 1209 and r["first_impossible_t"] is None
    det = {"p_init1": 0.0, "switch01": 0.0, "switch10": 1.0, "emit1_s0": 0.0, "emit1_s1": 1.0}
    r = strict_json(client.post("/api/stability", json={"params": det, "obs": [0, 0, 1, 0]}))
    assert r["first_impossible_t"] == 3 and r["first_underflow_t"] is None
    assert client.post("/api/stability", json={"T": 5001}).status_code == 422


def test_em_endpoint_with_post_hoc_alignment():
    sim = client.post("/api/simulate", json={"params": PRESET, "T": 300, "seed": 1}).json()
    truth = {"pi": [0.5, 0.5], "A": [[0.9, 0.1], [0.1, 0.9]], "B": [[0.8, 0.2], [0.2, 0.8]]}
    r = client.post("/api/em/fit", json={"obs": sim["obs"], "K": 2, "truth": truth})
    assert r.status_code == 200
    body = strict_json(r)
    assert body["status"] in ("converged", "max_iter")
    assert len(body["starts"]) == 3
    assert len(body["alignment"]["aligned_decoded"]) == 300
    for s in body["starts"]:
        assert all(b - a >= -1e-8 for a, b in zip(s["loglik"], s["loglik"][1:]))


def test_covariate_fit_and_slice():
    r = client.post("/api/covariate/fit", json={"T": 100, "separation": "high", "seed": 615})
    assert r.status_code == 200
    body = strict_json(r)
    fit = body["fit"]
    assert fit["status"] in ("converged", "failed")
    s = client.post("/api/optimization/slice", json={"x": body["x"], "obs": body["obs"], "separation": "high",
                                                     "theta": fit["theta"], "pair": [0, 1], "n": 5})
    assert s.status_code == 200
    assert np.array(s.json()["loglik"]).shape == (5, 5)
    big = client.post("/api/optimization/slice", json={"x": body["x"], "obs": body["obs"], "theta": fit["theta"],
                                                       "n": 99})
    assert big.status_code == 422
    same = client.post("/api/optimization/slice", json={"x": body["x"], "obs": body["obs"], "theta": fit["theta"],
                                                        "pair": [1, 1]})
    assert same.status_code == 422


def test_covariate_constant_rejected():
    r = client.post("/api/covariate/fit", json={"x": [1.0] * 10, "obs": [0, 1] * 5})
    assert r.status_code == 422 and "identifiable" in r.json()["error"]["message"]


def test_study_endpoint():
    r = client.get("/api/study")
    assert r.status_code == 200
    body = strict_json(r)
    assert body["full"]["summary"]["n_records"] == len(body["full"]["records"])
    assert client.get("/api/study/records.csv").status_code == 200


def test_weather_default_is_precomputed_and_reproducible():
    r = client.get("/api/applications/weather")
    assert r.status_code == 200
    body = strict_json(r)
    assert body["precomputed"] and body["n_days"] == 3653
    assert body["provenance"]["station"] == "USC00200230"
    fresh = fit_application(**DEFAULT_FIT_ARGS)
    assert fresh["fit"]["loglik"] == pytest.approx(body["fit"]["loglik"], rel=1e-12)
    np.testing.assert_allclose(fresh["params"]["A"], body["params"]["A"], rtol=1e-10)
    # states ordered by wet-day probability
    B = np.array(body["params"]["B"])
    assert B[0, 1] <= B[1, 1]


def test_weather_custom_fit_small_window():
    r = client.post("/api/applications/weather/fit", json={"start": "2024-01-01", "end": "2024-03-31",
                                                           "max_iter": 50, "n_starts": 2})
    assert r.status_code == 200
    assert r.json()["n_days"] == 91
    bad = client.post("/api/applications/weather/fit", json={"start": "2030-01-01"})
    assert bad.status_code == 422

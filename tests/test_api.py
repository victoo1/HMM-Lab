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


# ---- EM truth validation (review finding 3): malformed truth is a 422, never a 500

GOOD_TRUTH = {"pi": [0.5, 0.5], "A": [[0.9, 0.1], [0.1, 0.9]], "B": [[0.8, 0.2], [0.2, 0.8]]}
EM_BASE = {"obs": [0, 1, 1, 0, 1, 0, 0, 1, 1, 1], "K": 2, "M": 2, "n_starts": 1, "max_iter": 5}


@pytest.mark.parametrize("name,truth,code", [
    ("A_dict", {**GOOD_TRUTH, "A": {"a": 1}}, "validation_error"),  # was a 500
    ("B_3x2", {**GOOD_TRUTH, "B": [[0.5, 0.5]] * 3}, "invalid_truth"),  # was a 500
    ("A_3x3", {**GOOD_TRUTH, "A": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}, "invalid_truth"),
    ("A_ragged", {**GOOD_TRUTH, "A": [[1.0], [0.0, 1.0]]}, "invalid_truth"),
    ("A_empty", {**GOOD_TRUTH, "A": []}, "invalid_truth"),
    ("B_wrong_M", {**GOOD_TRUTH, "B": [[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]]}, "invalid_truth"),
    ("A_1d", {**GOOD_TRUTH, "A": [0.5, 0.5]}, "validation_error"),
    ("A_3d", {**GOOD_TRUTH, "A": [[[0.5, 0.5]] * 2] * 2}, "validation_error"),
    ("A_none", {**GOOD_TRUTH, "A": None}, "validation_error"),
    ("A_str", {**GOOD_TRUTH, "A": "x"}, "validation_error"),
    ("missing_B", {"A": GOOD_TRUTH["A"]}, "validation_error"),
    ("negative", {**GOOD_TRUTH, "A": [[1.1, -0.1], [0.1, 0.9]]}, "validation_error"),
    ("row_sum", {**GOOD_TRUTH, "A": [[0.5, 0.1], [0.1, 0.9]]}, "invalid_truth"),
    ("B_null", {**GOOD_TRUTH, "B": [[None, 0.2], [0.2, 0.8]]}, "validation_error"),
    ("pi_sum", {**GOOD_TRUTH, "pi": [0.7, 0.7]}, "invalid_truth"),
    ("pi_len", {**GOOD_TRUTH, "pi": [1.0]}, "invalid_truth"),
    ("extra_key", {**GOOD_TRUTH, "C": 1}, "validation_error"),
    ("not_object", [1, 2], "validation_error"),
])
def test_em_truth_validation_returns_structured_422(name, truth, code):
    r = TestClient(app, raise_server_exceptions=False).post("/api/em/fit", json={**EM_BASE, "truth": truth})
    assert r.status_code == 422, (name, r.status_code, r.text)
    err = r.json()["error"]
    assert err["code"] == code and err["message"]
    assert err["fields"] and any("truth" in f["loc"] for f in err["fields"])


def test_em_truth_valid_without_pi_and_with_inferred_M():
    truth = {"A": GOOD_TRUTH["A"], "B": GOOD_TRUTH["B"]}
    for body in ({**EM_BASE, "truth": truth}, {**{k: v for k, v in EM_BASE.items() if k != "M"}, "truth": truth}):
        r = client.post("/api/em/fit", json=body)
        assert r.status_code == 200, r.text
        assert "alignment" in r.json()


# ---- API contract (review finding 4): documented response schemas and operation ids

def test_openapi_operation_ids_unique_and_no_warnings():
    import collections
    import warnings

    from backend.main import app as fresh

    fresh.openapi_schema = None
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # FastAPI warns on duplicate operation ids
        spec = fresh.openapi()
    ids = collections.Counter(op["operationId"] for ops in spec["paths"].values() for op in ops.values())
    assert ids and max(ids.values()) == 1, ids
    assert "/api/{rest}" not in spec["paths"]  # the JSON-404 fallback is not an operation
    for path, ops in spec["paths"].items():
        for method, op in ops.items():
            assert "200" in op["responses"], (method, path)
            for status, resp in op["responses"].items():
                if status != "200":
                    ref = resp["content"]["application/json"]["schema"]["$ref"]
                    assert ref.endswith("/ErrorResponse"), (method, path, status)


def test_documented_response_schemas_match_real_responses():
    from backend import responses as R

    def check(model, resp):
        assert resp.status_code == 200, resp.text
        model.model_validate(resp.json())

    check(R.HealthResponse, client.get("/api/health"))
    sim = client.post("/api/simulate", json={"params": PRESET, "T": 30, "seed": 1})
    check(R.SimulateResponse, sim)
    check(R.InferenceResponse, client.post("/api/inference", json={"params": PRESET, "obs": [0, 1, 1]}))
    impossible = {**PRESET, "emit1_s0": 0.0, "emit1_s1": 0.0}
    r = client.post("/api/inference", json={"params": impossible, "obs": [1]})
    check(R.InferenceResponse, r)
    assert r.json()["loglik"] is None
    check(R.StabilityResponse, client.post("/api/stability", json={"params": PRESET, "T": 1500, "seed": 615}))
    check(R.EMResponse, client.post("/api/em/fit", json={"obs": sim.json()["obs"], "K": 2, "n_starts": 1, "max_iter": 5}))
    check(R.EMResponse, client.post("/api/em/fit", json={"obs": sim.json()["obs"], "K": 2, "n_starts": 1, "max_iter": 5,
                                                         "truth": GOOD_TRUTH}))
    cov = client.post("/api/covariate/fit", json={"T": 100, "separation": "high", "seed": 3})
    check(R.CovariateResponse, cov)
    c = cov.json()
    check(R.SliceResponse, client.post("/api/optimization/slice", json={
        "x": c["x"], "obs": c["obs"], "separation": "high", "theta": c["fit"]["theta"], "pair": [0, 1], "n": 3, "span": 1}))
    check(R.StudyResponse, client.get("/api/study"))
    check(R.ApplicationResponse, client.get("/api/applications/weather"))
    check(R.ApplicationResponse, client.post("/api/applications/weather/fit", json={
        "n_starts": 1, "max_iter": 20, "tol": 1e-4, "start": "2024-01-01", "end": "2024-03-31"}))
    err = client.post("/api/simulate", json={"T": -1})
    assert err.status_code == 422
    R.ErrorResponse.model_validate(err.json())

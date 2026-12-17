"""FastAPI service: same-origin /api endpoints plus the compiled React app.

Run locally:
    .venv/Scripts/python.exe -m uvicorn backend.main:app --port 8000

Handlers are thin: validation via Pydantic, computation in ``hmmlab``.
CPU-heavy endpoints are plain ``def`` so FastAPI runs them in its threadpool (off the
event loop); a semaphore bounds how many run at once.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from hmmlab import application, covariate, simulate, stability, two_state_binary
from hmmlab.em import align_states, apply_alignment, fit_em, model_from_params, relabel_path
from hmmlab.inference import infer_all

from . import responses as R
from . import schemas as S
from .serialize import arr, num

ROOT = Path(__file__).resolve().parents[1]
DIST = Path(os.environ.get("HMMLAB_DIST", ROOT / "frontend" / "dist"))
STUDY_DIR = ROOT / "data" / "monte_carlo"
MAX_CONCURRENT = int(os.environ.get("HMMLAB_MAX_CONCURRENT", "2"))


def _operation_id(route) -> str:
    """Stable, readable OpenAPI operation ids: the handler name without the _ep suffix."""
    return route.name.removesuffix("_ep")


app = FastAPI(title="HMM Lab API", version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json",
              generate_unique_id_function=_operation_id)
_slots = threading.BoundedSemaphore(MAX_CONCURRENT)


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, fields=None):
        self.status, self.code, self.message, self.fields = status, code, message, fields or []


def _rid(request: Request) -> str:
    rid = request.headers.get("x-request-id", "")
    return rid[:64] if rid else uuid.uuid4().hex


def _error(request: Request, status: int, code: str, message: str, fields=None) -> JSONResponse:
    rid = _rid(request)
    return JSONResponse(
        status_code=status,
        content={"request_id": rid, "error": {"code": code, "message": message, "fields": fields or []}},
        headers={"x-request-id": rid},
    )


@app.exception_handler(ApiError)
async def _api_error(request: Request, exc: ApiError):
    return _error(request, exc.status, exc.code, exc.message, exc.fields)


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    fields = [{"loc": [str(p) for p in e.get("loc", [])], "msg": e.get("msg", "")} for e in exc.errors()]
    first = fields[0]["msg"] if fields else "invalid request"
    return _error(request, 422, "validation_error", f"Invalid input: {first}", fields)


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
    return _error(request, exc.status_code, code, str(exc.detail))


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception):
    return _error(request, 500, "internal_error", "Unexpected server error; please retry.")


def ok(request: Request, payload: dict) -> JSONResponse:
    rid = _rid(request)
    return JSONResponse({"request_id": rid, **payload}, headers={"x-request-id": rid})


@contextmanager
def heavy():
    """Bound concurrent CPU-heavy requests."""
    if not _slots.acquire(timeout=60):
        raise ApiError(503, "busy", "The server is busy with other computations; retry shortly.")
    try:
        yield
    finally:
        _slots.release()


def _model(p: S.TwoStateParams):
    try:
        return two_state_binary(p.p_init1, (p.switch01, p.switch10), (p.emit1_s0, p.emit1_s1))
    except ValueError as err:
        raise ApiError(422, "invalid_model", str(err)) from err


def _value_error(err: ValueError, code="invalid_input"):
    return ApiError(422, code, str(err))


# ------------------------------------------------------------------ endpoints

@app.get("/api/health", responses=R.docs(R.HealthResponse))
def health(request: Request):
    return ok(request, {"status": "ok", "frontend_built": (DIST / "index.html").exists()})


@app.post("/api/simulate", responses=R.docs(R.SimulateResponse, 422))
def simulate_ep(req: S.SimulateRequest, request: Request):
    model = _model(req.params)
    states, obs = simulate(model, req.T, req.seed)
    return ok(request, {"states": states.tolist(), "obs": obs.tolist(), "T": req.T, "seed": req.seed,
                        "params": req.params.model_dump()})


def inference_payload(model, obs) -> dict:
    T = len(obs)
    res = infer_all(model, obs)
    f, b, sm, v = res["forward"], res["backward"], res["smoothing"], res["viterbi"]
    with np.errstate(divide="ignore"):
        log_A = model.log_transitions(T)
        log_pi = np.log(model.pi)
    return {
        "T": T,
        "K": model.n_states,
        "log_pi": arr(log_pi),
        "log_A": arr(log_A),  # (T-1, K, K): transition leaving time t (UI t+1)
        "log_emit": arr(f.log_emit),
        "loglik": num(f.loglik),
        "possible": bool(np.isfinite(f.loglik)),
        "forward": {"log_alpha": arr(f.log_alpha), "candidates": arr(f.candidates), "log_norm": arr(f.log_norm),
                    "filtered": arr(f.filtered), "filtered_defined": f.filtered_defined.tolist()},
        "backward": {"log_beta": arr(b.log_beta), "terms": arr(b.terms), "loglik": num(b.loglik)},
        "smoothing": {"smoothed": arr(sm.smoothed), "log_joint": arr(sm.log_joint), "defined": sm.defined},
        "viterbi": {"log_delta": arr(v.log_delta), "candidates": arr(v.candidates), "pointers": v.pointers.tolist(),
                    "best_score": num(v.best_score), "path": None if v.path is None else v.path.tolist()},
        "null_means": "log values of null are log 0 = -infinity",
    }


@app.post("/api/inference", responses=R.docs(R.InferenceResponse, 422, 503))
def inference_ep(req: S.InferenceRequest, request: Request):
    if req.covariate is not None:
        try:
            p = req.params
            model = covariate.covariate_model(req.covariate.theta, req.covariate.x,
                                              pi=np.array([1 - p.p_init1, p.p_init1]),
                                              B=np.array([[1 - p.emit1_s0, p.emit1_s0], [1 - p.emit1_s1, p.emit1_s1]]))
        except ValueError as err:
            raise _value_error(err) from err
    else:
        model = _model(req.params)
    with heavy():
        return ok(request, inference_payload(model, req.obs))


@app.post("/api/stability", responses=R.docs(R.StabilityResponse, 422, 503))
def stability_ep(req: S.StabilityRequest, request: Request):
    model = _model(req.params)
    if req.obs is not None:
        if not req.obs or any(v not in (0, 1) for v in req.obs):
            raise ApiError(422, "invalid_input", "observations must be a non-empty list of 0/1 values")
        obs = np.array(req.obs)
    else:
        _, obs = simulate(model, req.T, req.seed)
    with heavy():
        r = stability.compare(model, obs)
    ex = stability.lse_example([-1000.0, -1001.0, -1002.5])

    def t_ui(v):
        return None if v is None else v + 1

    return ok(request, {
        "T": int(len(obs)),
        "obs": obs.tolist(),
        "log_prefix": arr(r.log_prefix),
        "naive_prefix": [float(v) for v in r.naive_prefix],
        "naive_log_prefix": arr(r.naive_log_prefix),
        "first_subnormal_t": t_ui(r.first_subnormal),
        "first_underflow_t": t_ui(r.first_underflow),
        "first_impossible_t": t_ui(r.first_impossible),
        "agree_until_t": r.agree_until,
        "min_subnormal_log": float(np.log(np.nextafter(0, 1))),
        "tiny_log": float(np.log(np.finfo(float).tiny)),
        "lse_example": {k: (arr(v) if isinstance(v, list) else num(v)) for k, v in ex.items()},
    })


def _validate_truth(truth: S.TruthParams, K: int, M: int):
    """Check truth dimensions and probabilities before fitting; return (A, B) arrays or raise 422."""
    def bad(field: str, msg: str):
        return ApiError(422, "invalid_truth", f"truth.{field}: {msg}",
                        [{"loc": ["body", "truth", field], "msg": msg}])

    def matrix(field: str, rows, n_cols: int, what: str):
        if len(rows) != K or any(len(r) != n_cols for r in rows):
            shape = f"{len(rows)} rows with lengths {sorted({len(r) for r in rows})}"
            raise bad(field, f"must be a {K} x {n_cols} {what} (K={K}, M={M}); got {shape}")
        m = np.asarray(rows, dtype=float)
        sums = m.sum(axis=1)
        if not np.allclose(sums, 1.0, rtol=0.0, atol=1e-6):
            raise bad(field, f"each row must sum to 1 (got {[round(float(v), 6) for v in sums]})")
        return m

    A = matrix("A", truth.A, K, "transition matrix")
    B = matrix("B", truth.B, M, "emission matrix")
    if truth.pi is not None:
        if len(truth.pi) != K:
            raise bad("pi", f"must have length K={K}; got {len(truth.pi)}")
        if abs(sum(truth.pi) - 1.0) > 1e-6:
            raise bad("pi", f"must sum to 1 (got {round(sum(truth.pi), 6)})")
    return A, B


@app.post("/api/em/fit", responses=R.docs(R.EMResponse, 422, 503))
def em_fit_ep(req: S.EMRequest, request: Request):
    t0 = time.perf_counter()
    truth_AB = None
    if req.truth is not None and min(req.obs) >= 0:  # bad obs are reported by fit_em
        # Validate before the (expensive) fit; malformed truth is a client error, never a 500.
        M_eff = req.M if req.M is not None else max(req.obs) + 1
        truth_AB = _validate_truth(req.truth, req.K, M_eff)
    try:
        with heavy():
            res = fit_em(req.obs, K=req.K, M=req.M, n_starts=req.n_starts, max_iter=req.max_iter, tol=req.tol,
                         seed=req.seed, learn_pi=req.learn_pi, pi_fixed=req.pi_fixed)
    except ValueError as err:
        raise _value_error(err) from err
    runtime = time.perf_counter() - t0
    starts = [{"start": s.start, "status": s.status, "loglik": arr(s.loglik), "params": s.params,
               "decreases": s.decreases, "retained_rows": s.retained_rows, "message": s.message}
              for s in res.starts]
    out = {"status": res.status, "best_start": res.best_start, "starts": starts, "runtime_s": runtime}
    if res.best is not None:
        est = res.best.final
        inf = infer_all(model_from_params(est), req.obs)
        decoded = inf["viterbi"].path
        out["decoded"] = None if decoded is None else decoded.tolist()
        out["smoothed"] = arr(inf["smoothing"].smoothed)
        # Truth is used only here, after fitting, for display alignment.
        if truth_AB is not None:
            A_t, B_t = truth_AB
            perm = align_states(est["A"], est["B"], A_t, B_t)
            out["alignment"] = {
                "perm": perm.tolist(),
                "cost": "squared Frobenius distance of B and A after relabelling (exhaustive over permutations)",
                "aligned_params": apply_alignment(est, perm),
                "aligned_history": [apply_alignment(p, perm) for p in res.best.params],
                "aligned_decoded": None if decoded is None else relabel_path(decoded, perm).tolist(),
                "aligned_smoothed": None if decoded is None else arr(inf["smoothing"].smoothed[:, perm]),
            }
    return ok(request, out)


@app.post("/api/covariate/fit", responses=R.docs(R.CovariateResponse, 422, 503))
def covariate_fit_ep(req: S.CovariateFitRequest, request: Request):
    simulated = req.x is None
    try:
        if simulated:
            x, states, y = covariate.simulate_covariate(req.T, req.seed, separation=req.separation)
        else:
            x, states, y = np.asarray(req.x, float), None, np.asarray(req.obs, int)
        with heavy():
            fit = covariate.fit_covariate(x, y, separation=req.separation)  # no truth, no states
    except ValueError as err:
        raise _value_error(err) from err
    starts = [{"start": list(s.start), "theta": s.theta, "nll": num(s.nll), "converged": s.converged,
               "message": s.message, "n_iter": s.n_iter, "n_evals": s.n_evals, "iterates": s.iterates,
               "objective": arr(s.objective), "boundary": s.boundary, "error": s.error} for s in fit.starts]
    return ok(request, {
        "simulated": simulated,
        "T": int(len(y)),
        "separation": req.separation,
        "seed": req.seed if simulated else None,
        "x": x.tolist(),
        "obs": y.tolist(),
        "true_states": None if states is None else states.tolist(),
        "truth": dict(zip(covariate.THETA_NAMES, covariate.DEFAULT_TRUTH.tolist())) if simulated else None,
        "emission_y1": covariate.EMISSION_Y1[req.separation],
        "pi": covariate.DEFAULT_PI.tolist(),
        "names": list(covariate.THETA_NAMES),
        "bounds": list(covariate.BOUNDS),
        "fit": {"status": fit.status, "theta": fit.theta, "loglik": num(fit.loglik), "best_start": fit.best_start,
                "boundary": fit.boundary, "boundary_params": fit.boundary_params, "runtime_s": fit.runtime_s,
                "starts": starts},
    })


@app.post("/api/optimization/slice", responses=R.docs(R.SliceResponse, 422, 503))
def slice_ep(req: S.SliceRequest, request: Request):
    t0 = time.perf_counter()
    try:
        with heavy():
            gi, gj, ll = covariate.likelihood_slice(req.x, req.obs, req.theta, req.pair, req.n, req.span,
                                                    separation=req.separation)
    except ValueError as err:
        raise _value_error(err) from err
    return ok(request, {"pair": list(req.pair), "names": [covariate.THETA_NAMES[k] for k in req.pair],
                        "grid_i": gi.tolist(), "grid_j": gj.tolist(), "loglik": arr(ll),
                        "fixed": list(req.theta), "n": req.n, "runtime_s": time.perf_counter() - t0,
                        "label": "conditional slice: other coefficients fixed at the supplied values"})


def _read_study(name: str):
    d = STUDY_DIR / name
    if not (d / "summary.json").exists():
        return None
    recs = [json.loads(line) for line in (d / "records.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    recs.sort(key=lambda r: (r["scenario_index"], r["replicate"]))
    slim = [{k: r[k] for k in ("scenario", "T", "separation", "replicate", "status", "theta", "loglik",
                               "loglik_truth", "boundary", "boundary_params", "runtime_s", "error")} for r in recs]
    return {"name": name, "summary": json.loads((d / "summary.json").read_text(encoding="utf-8")),
            "metadata": json.loads((d / "metadata.json").read_text(encoding="utf-8")), "records": slim}


@app.get("/api/study", responses=R.docs(R.StudyResponse, 404))
def study_ep(request: Request):
    full, pilot = _read_study("full"), _read_study("pilot")
    if full is None and pilot is None:
        raise ApiError(404, "study_missing", "No precomputed study results found; run experiments/run_monte_carlo.py.")
    return ok(request, {"full": full, "pilot_summary": None if pilot is None else pilot["summary"],
                        "truth": dict(zip(covariate.THETA_NAMES, covariate.DEFAULT_TRUTH.tolist()))})


@app.get("/api/study/records.csv", response_class=FileResponse,
         responses={200: {"content": {"text/csv": {}}, "description": "one row per replicate"}, **R.docs(None, 404)})
def study_csv(request: Request):
    p = STUDY_DIR / "full" / "records.csv"
    if not p.exists():
        raise ApiError(404, "study_missing", "records.csv not found")
    return FileResponse(p, media_type="text/csv", filename="hmmlab_monte_carlo_records.csv")


@app.get("/api/applications/weather", responses=R.docs(R.ApplicationResponse))
def weather_default(request: Request):
    try:
        out = application.default_fit()
    except (OSError, ValueError) as err:
        raise ApiError(500, "dataset_error", f"could not load the bundled dataset: {err}") from err
    return ok(request, {**out, "provenance": application.provenance(), "precomputed": True})


@app.post("/api/applications/weather/fit", responses=R.docs(R.ApplicationResponse, 422, 503))
def weather_fit(req: S.ApplicationFitRequest, request: Request):
    try:
        with heavy():
            out = application.fit_application(K=req.K, n_starts=req.n_starts, max_iter=req.max_iter, tol=req.tol,
                                              seed=req.seed, threshold_mm=req.threshold_mm, start=req.start,
                                              end=req.end)
    except ValueError as err:
        raise _value_error(err) from err
    return ok(request, {**out, "provenance": application.provenance(), "precomputed": False})


# JSON 404 for unknown /api paths; an error fallback, not an operation, so not in the schema.
@app.api_route("/api/{rest:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"], include_in_schema=False)
def api_not_found(rest: str, request: Request):
    raise ApiError(404, "not_found", f"No API endpoint /api/{rest}")


# ------------------------------------------------------------- SPA serving

if (DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


@app.get("/{path:path}", include_in_schema=False)
def spa(path: str):
    index = DIST / "index.html"
    candidate = (DIST / path).resolve()
    if path and candidate.is_file() and DIST.resolve() in candidate.parents:
        return FileResponse(candidate)
    if index.exists():
        return FileResponse(index, headers={"cache-control": "no-cache"})
    return Response("Frontend not built. Run `npm run build` in frontend/.", status_code=503, media_type="text/plain")

"""Response schemas for the OpenAPI document.

Handlers build their JSON with ``ok()``, so these models are used only to document the
responses (``responses=`` on each route); FastAPI does not run them at request time.
tests/test_api.py::test_documented_response_schemas_match_real_responses validates a
real response from every endpoint against its model, so the documentation cannot drift.

Top-level fields are listed exactly (extra fields are forbidden); deeply nested traces
are documented as generic lists or objects. In every log-valued array, null means
log 0 = -infinity (JSON has no infinity).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Matrix = list[list[float | None]]


class Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(description="echo of x-request-id, or a generated id")


class FieldErrorBody(BaseModel):
    loc: list[str]
    msg: str


class ErrorBody(BaseModel):
    code: str = Field(description="machine-readable code, e.g. validation_error, invalid_truth, busy, not_found")
    message: str
    fields: list[FieldErrorBody] = []


class ErrorResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    error: ErrorBody


class HealthResponse(Doc):
    status: Literal["ok"]
    frontend_built: bool


class SimulateResponse(Doc):
    states: list[int]
    obs: list[int]
    T: int
    seed: int
    params: dict[str, float]


class InferenceResponse(Doc):
    T: int
    K: int
    log_pi: list[float | None]
    log_A: list[Matrix] = Field(description="(T-1, K, K): transition leaving time t")
    log_emit: Matrix
    loglik: float | None
    possible: bool
    forward: dict[str, Any]
    backward: dict[str, Any]
    smoothing: dict[str, Any]
    viterbi: dict[str, Any]
    null_means: str


class StabilityResponse(Doc):
    T: int
    obs: list[int]
    log_prefix: list[float | None]
    naive_prefix: list[float]
    naive_log_prefix: list[float | None]
    first_subnormal_t: int | None
    first_underflow_t: int | None
    first_impossible_t: int | None
    agree_until_t: int | None
    min_subnormal_log: float
    tiny_log: float
    lse_example: dict[str, Any]


class EMResponse(Doc):
    status: Literal["converged", "max_iter", "failed"]
    best_start: int | None
    starts: list[dict[str, Any]]
    runtime_s: float
    decoded: list[int] | None = None
    smoothed: Matrix | None = None
    alignment: dict[str, Any] | None = Field(None, description="present only when truth was supplied")


class CovariateResponse(Doc):
    simulated: bool
    T: int
    separation: str
    seed: int | None
    x: list[float]
    obs: list[int]
    true_states: list[int] | None
    truth: dict[str, float] | None
    emission_y1: list[float]
    pi: list[float]
    names: list[str]
    bounds: list[float]
    fit: dict[str, Any]


class SliceResponse(Doc):
    pair: list[int]
    names: list[str]
    grid_i: list[float]
    grid_j: list[float]
    loglik: Matrix
    fixed: list[float]
    n: int
    runtime_s: float
    label: str


class StudyResponse(Doc):
    full: dict[str, Any] | None
    pilot_summary: dict[str, Any] | None
    truth: dict[str, float]


class ApplicationResponse(Doc):
    dates: list[str]
    prcp_mm: list[float | None]
    obs: list[int]
    threshold_mm: float
    n_days: int
    wet_fraction: float
    fit: dict[str, Any]
    params: dict[str, Any]
    state_order: str
    expected_duration_days: list[float | None]
    smoothed: Matrix
    viterbi: list[int] | None
    filtered: Matrix
    provenance: dict[str, Any]
    precomputed: bool


def docs(model: type[BaseModel] | None, *errors: int) -> dict:
    """``responses=`` mapping: the success model plus the structured error body for each status."""
    out: dict = {} if model is None else {200: {"model": model}}
    for status in errors:
        out[status] = {"model": ErrorResponse}
    out[500] = {"model": ErrorResponse, "description": "unexpected server error"}
    return out

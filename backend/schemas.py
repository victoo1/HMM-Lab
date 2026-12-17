"""Pydantic request schemas and documented limits (SPEC.md section 10)."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---- limits (enforced server-side; mirrored in the frontend) ----
MAX_T_INFERENCE = 5000  # uploads; the trellis shows a window of at most 30 times
MAX_T_SIMULATE = 5000
MAX_T_STABILITY = 5000
MAX_T_EM = 5000
MAX_T_COVARIATE = 2000
MAX_EM_ITER = 1000
MAX_EM_STARTS = 10
MAX_K = 5
MAX_M = 10
MAX_SLICE_N = 31  # default 15; see docs/performance.md
DEFAULT_SLICE_N = 15

Prob = Field(ge=0.0, le=1.0)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TwoStateParams(Strict):
    """UI parameters for the two-state binary model; complements are derived."""

    p_init1: float = Field(0.5, ge=0, le=1, description="P(S_1 = 1)")
    switch01: float = Field(0.1, ge=0, le=1, description="P(S_{t+1}=1 | S_t=0)")
    switch10: float = Field(0.1, ge=0, le=1, description="P(S_{t+1}=0 | S_t=1)")
    emit1_s0: float = Field(0.2, ge=0, le=1, description="P(Y=1 | S=0)")
    emit1_s1: float = Field(0.8, ge=0, le=1, description="P(Y=1 | S=1)")


class SimulateRequest(Strict):
    params: TwoStateParams = TwoStateParams()
    T: int = Field(12, ge=1, le=MAX_T_SIMULATE)
    seed: int = Field(615, ge=0, le=2**32 - 1)


class CovariateTransitions(Strict):
    """Time-varying transitions from covariates: x has length T; x_T is unused."""

    x: list[float]
    theta: tuple[float, float, float, float]

    @model_validator(mode="after")
    def _finite(self):
        import math

        if not all(math.isfinite(v) for v in self.x) or not all(math.isfinite(v) for v in self.theta):
            raise ValueError("covariates and coefficients must be finite")
        return self


class InferenceRequest(Strict):
    params: TwoStateParams = TwoStateParams()
    obs: list[int] = Field(min_length=1, max_length=MAX_T_INFERENCE)
    covariate: CovariateTransitions | None = None

    @model_validator(mode="after")
    def _check(self):
        if any(v not in (0, 1) for v in self.obs):
            raise ValueError("observations must be 0 or 1")
        if self.covariate is not None and len(self.covariate.x) != len(self.obs):
            raise ValueError("covariate column must have the same length as the observations")
        return self


class StabilityRequest(Strict):
    params: TwoStateParams = TwoStateParams()
    T: int = Field(2000, ge=1, le=MAX_T_STABILITY)
    seed: int = Field(615, ge=0, le=2**32 - 1)
    obs: list[int] | None = Field(None, max_length=MAX_T_STABILITY, description="use these instead of simulating")


ProbValue = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class TruthParams(Strict):
    """Known generating parameters, used only after fitting for label alignment.

    Shapes and row sums are checked against K and M in the handler, before fitting.
    """

    pi: list[ProbValue] | None = Field(None, description="length K; optional")
    A: list[list[ProbValue]] = Field(description="K x K transition matrix, rows sum to 1")
    B: list[list[ProbValue]] = Field(description="K x M emission matrix, rows sum to 1")


class EMRequest(Strict):
    obs: list[int] = Field(min_length=1, max_length=MAX_T_EM)
    K: int = Field(2, ge=1, le=MAX_K)
    M: int | None = Field(None, ge=1, le=MAX_M)
    n_starts: int = Field(3, ge=1, le=MAX_EM_STARTS)
    max_iter: int = Field(200, ge=1, le=MAX_EM_ITER)
    tol: float = Field(1e-6, gt=0, le=1.0)
    seed: int = Field(0, ge=0, le=2**32 - 1)
    learn_pi: bool = True
    pi_fixed: list[float] | None = None
    truth: TruthParams | None = Field(None, description="optional {pi,A,B}; used only after fitting for label alignment")
    true_states: list[int] | None = Field(None, description="optional; used only after fitting for display")


class CovariateFitRequest(Strict):
    T: Literal[100, 500] | None = 100
    separation: Literal["low", "high"] = "high"
    seed: int = Field(615, ge=0, le=2**32 - 1)
    x: list[float] | None = Field(None, max_length=MAX_T_COVARIATE)
    obs: list[int] | None = Field(None, max_length=MAX_T_COVARIATE)

    @model_validator(mode="after")
    def _check(self):
        if (self.x is None) != (self.obs is None):
            raise ValueError("provide both x and obs, or neither (to simulate)")
        return self


class SliceRequest(Strict):
    x: list[float] = Field(min_length=2, max_length=MAX_T_COVARIATE)
    obs: list[int] = Field(min_length=2, max_length=MAX_T_COVARIATE)
    separation: Literal["low", "high"] = "high"
    theta: tuple[float, float, float, float]
    pair: tuple[int, int] = (0, 1)
    n: int = Field(DEFAULT_SLICE_N, ge=3, le=MAX_SLICE_N)
    span: float = Field(2.0, gt=0, le=8.0)

    @model_validator(mode="after")
    def _check(self):
        i, j = self.pair
        if not (0 <= i < 4 and 0 <= j < 4) or i == j:
            raise ValueError("pair must name two different coefficients (indices 0-3)")
        return self


class ApplicationFitRequest(Strict):
    K: int = Field(2, ge=2, le=3)
    n_starts: int = Field(5, ge=1, le=MAX_EM_STARTS)
    max_iter: int = Field(500, ge=1, le=MAX_EM_ITER)
    tol: float = Field(1e-8, gt=0, le=1.0)
    seed: int = Field(0, ge=0, le=2**32 - 1)
    threshold_mm: float = Field(0.0, ge=0.0, le=50.0, description="wet day: precipitation > threshold")
    start: str | None = Field(None, description="first date (inclusive), YYYY-MM-DD")
    end: str | None = Field(None, description="last date (inclusive), YYYY-MM-DD")

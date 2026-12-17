"""Covariate-dependent two-state HMM (SPEC.md section 7.2).

For the outgoing transition t -> t+1 with covariate x_t (UI time t, offsets 0..T-2):

    q01_t = logistic(alpha01 + beta01 * x_t)   P(S_{t+1}=1 | S_t=0)
    q10_t = logistic(alpha10 + beta10 * x_t)   P(S_{t+1}=0 | S_t=1)
    A_t   = [[1 - q01_t, q01_t], [q10_t, 1 - q10_t]]

theta = (alpha01, beta01, alpha10, beta10). Only theta is estimated; pi and the
emission matrix are fixed. The last covariate x_T has no outgoing transition and
is ignored by the likelihood.

The objective is the negative observed-data log likelihood computed by the log-space
Forward algorithm. Its exact gradient comes from Forward-Backward pairwise posteriors:

    d loglik / d z01_t = xi_t(0,1) - q01_t * (xi_t(0,0) + xi_t(0,1))

and similarly for z10_t, multiplied by x_t for the slopes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .forward import safe_log
from .inference import log_forward_backward, log_forward_loglik, posteriors
from .model import HMM

THETA_NAMES = ("alpha01", "beta01", "alpha10", "beta10")
DEFAULT_TRUTH = np.array([-1.0, 0.8, -0.8, -0.6])
DEFAULT_PI = np.array([0.5, 0.5])
EMISSION_Y1 = {"high": (0.15, 0.85), "low": (0.35, 0.65)}
BOUNDS = (-8.0, 8.0)
BOUNDARY_TOL = 1e-4
STARTS = (
    (0.0, 0.0, 0.0, 0.0),
    (-1.0, 0.0, -1.0, 0.0),
    (-1.0, -0.5, -1.0, 0.5),
)
MAXITER = 500
FTOL = 1e-10  # L-BFGS-B factr-equivalent relative reduction tolerance
GTOL = 1e-6


def log_sigmoid(z):
    """log(1 / (1 + exp(-z))) without overflow."""
    return -np.logaddexp(0.0, -np.asarray(z, dtype=float))


def emission_matrix(separation: str) -> np.ndarray:
    e0, e1 = EMISSION_Y1[separation]
    return np.array([[1 - e0, e0], [1 - e1, e1]])


def transition_logs(theta, x_out) -> np.ndarray:
    """log A_t for outgoing covariates x_out (length T-1): shape (T-1, 2, 2)."""
    a01, b01, a10, b10 = theta
    x_out = np.asarray(x_out, dtype=float)
    z01 = a01 + b01 * x_out
    z10 = a10 + b10 * x_out
    log_A = np.empty((x_out.size, 2, 2))
    log_A[:, 0, 1] = log_sigmoid(z01)
    log_A[:, 0, 0] = log_sigmoid(-z01)
    log_A[:, 1, 0] = log_sigmoid(z10)
    log_A[:, 1, 1] = log_sigmoid(-z10)
    return log_A


def transition_matrices(theta, x_out) -> np.ndarray:
    return np.exp(transition_logs(theta, x_out))


def covariate_model(theta, x, pi=DEFAULT_PI, B=None, separation="high") -> HMM:
    """Time-varying HMM for a covariate sequence x of length T (uses x[:-1])."""
    B = emission_matrix(separation) if B is None else np.asarray(B, float)
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return HMM(pi=pi, A=np.eye(2), B=B)
    log_A = transition_logs(theta, x[:-1])
    # Keep the exact log transitions for inference: exp() can underflow a finite log
    # probability (e.g. log_sigmoid(-1000)) to 0, which would make a possible sequence
    # look impossible. A (renormalized against rounding) is kept for display/simulation.
    A = np.exp(log_A)
    A = A / A.sum(axis=2, keepdims=True)
    return HMM(pi=pi, A=A, B=B, log_A=log_A)


def simulate_covariate(T: int, seed, theta=DEFAULT_TRUTH, pi=DEFAULT_PI, separation="high"):
    """Simulate x ~ N(0,1) iid, then states and observations. Returns (x, states, y).

    ``seed`` may be an int or a numpy SeedSequence.
    """
    if T < 2:
        raise ValueError("covariate simulation requires T >= 2")
    rng = np.random.default_rng(seed)
    B = emission_matrix(separation)
    x = rng.standard_normal(T)
    A = transition_matrices(theta, x[:-1])
    s = np.empty(T, dtype=int)
    y = np.empty(T, dtype=int)
    s[0] = rng.choice(2, p=pi)
    y[0] = rng.choice(2, p=B[s[0]])
    for t in range(1, T):
        s[t] = rng.choice(2, p=A[t - 1, s[t - 1]] / A[t - 1, s[t - 1]].sum())
        y[t] = rng.choice(2, p=B[s[t]])
    return x, s, y


# --------------------------------------------------------------- objective

class Objective:
    """Negative log likelihood in theta and its exact gradient, with evaluation cache."""

    def __init__(self, x, y, pi=DEFAULT_PI, B=None, separation="high"):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=int)
        validate_covariate_data(x, y)
        B = emission_matrix(separation) if B is None else np.asarray(B, float)
        self.x_out = x[:-1]
        self.log_pi = safe_log(pi)
        self.log_emit = safe_log(B[:, y].T)
        self.n_evals = 0
        self._cache: dict[bytes, tuple[float, np.ndarray]] = {}

    def nll(self, theta) -> float:
        """Likelihood-only path (no gradient, no trace)."""
        ll = log_forward_loglik(self.log_pi, transition_logs(theta, self.x_out), self.log_emit)
        return -ll

    def value_and_grad(self, theta):
        theta = np.asarray(theta, dtype=float)
        key = theta.tobytes()
        if key in self._cache:
            return self._cache[key]
        self.n_evals += 1
        log_A = transition_logs(theta, self.x_out)
        ll, la, lb = log_forward_backward(self.log_pi, log_A, self.log_emit)
        if not np.isfinite(ll):
            out = (np.inf, np.full(4, np.nan))
        else:
            _, xi = posteriors(la, lb, log_A, self.log_emit, ll)
            q01 = np.exp(log_A[:, 0, 1])
            q10 = np.exp(log_A[:, 1, 0])
            g01 = xi[:, 0, 1] - q01 * (xi[:, 0, 0] + xi[:, 0, 1])
            g10 = xi[:, 1, 0] - q10 * (xi[:, 1, 0] + xi[:, 1, 1])
            grad_ll = np.array([g01.sum(), (g01 * self.x_out).sum(), g10.sum(), (g10 * self.x_out).sum()])
            out = (-ll, -grad_ll)
        self._cache[key] = out
        return out


def validate_covariate_data(x, y) -> None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError("covariate and observation sequences must be 1-D with equal length")
    if x.size < 2:
        raise ValueError("covariate fitting requires T >= 2")
    if not np.all(np.isfinite(x)):
        raise ValueError("covariates must be finite")
    if np.ptp(x[:-1]) == 0:
        raise ValueError(
            "covariates x_1..x_{T-1} are constant: intercept and slope are not separately identifiable"
        )
    if np.any((y != 0) & (y != 1)):
        raise ValueError("observations must be 0 or 1")


# --------------------------------------------------------------------- fit

@dataclass
class StartResult:
    start: tuple
    theta: list
    nll: float
    converged: bool
    message: str
    n_iter: int
    n_evals: int
    iterates: list = field(default_factory=list)  # accepted iterates incl. start
    objective: list = field(default_factory=list)  # nll at each accepted iterate
    boundary: bool = False
    error: str | None = None


@dataclass
class CovariateFit:
    status: str  # "converged" or "failed"
    theta: list | None
    loglik: float | None
    best_start: int | None
    boundary: bool
    boundary_params: list
    runtime_s: float
    starts: list


def _fit_one_start(obj: Objective, start) -> StartResult:
    iterates = [np.array(start, float)]
    objective = []
    f0, _ = obj.value_and_grad(iterates[0])
    objective.append(float(f0))

    def callback(xk):
        xk = np.array(xk, float)
        iterates.append(xk.copy())
        objective.append(float(obj.value_and_grad(xk)[0]))

    try:
        res = minimize(
            obj.value_and_grad,
            np.array(start, float),
            jac=True,
            method="L-BFGS-B",
            bounds=[BOUNDS] * 4,
            callback=callback,
            options={"maxiter": MAXITER, "ftol": FTOL, "gtol": GTOL},
        )
    except Exception as err:  # numerical failure inside the optimizer
        return StartResult(tuple(start), None, float("inf"), False, "exception", 0, obj.n_evals,
                           [it.tolist() for it in iterates], objective, error=str(err))
    theta = np.asarray(res.x, float)
    finite = bool(np.isfinite(res.fun))
    boundary = bool(np.any(np.abs(np.abs(theta) - BOUNDS[1]) <= BOUNDARY_TOL))
    return StartResult(
        start=tuple(start),
        theta=theta.tolist(),
        nll=float(res.fun),
        converged=bool(res.success) and finite,
        message=str(res.message),
        n_iter=int(res.nit),
        n_evals=obj.n_evals,
        iterates=[it.tolist() for it in iterates],
        objective=objective,
        boundary=boundary,
    )


def fit_covariate(x, y, pi=DEFAULT_PI, B=None, separation="high", starts=STARTS) -> CovariateFit:
    """Estimate theta by L-BFGS-B from deterministic starts; select the best converged finite solution.

    Truth and hidden states are never inputs.
    """
    t0 = time.perf_counter()
    results = []
    for s in starts:
        obj = Objective(x, y, pi=pi, B=B, separation=separation)  # fresh eval counter per start
        results.append(_fit_one_start(obj, s))
    ok = [i for i, r in enumerate(results) if r.converged and np.isfinite(r.nll)]
    runtime = time.perf_counter() - t0
    if not ok:
        return CovariateFit("failed", None, None, None, False, [], runtime, results)
    best = min(ok, key=lambda i: results[i].nll)
    theta = np.array(results[best].theta)
    flags = [THETA_NAMES[k] for k in range(4) if abs(abs(theta[k]) - BOUNDS[1]) <= BOUNDARY_TOL]
    return CovariateFit("converged", theta.tolist(), -results[best].nll, best, bool(flags), flags, runtime, results)


def likelihood_slice(x, y, theta, pair=(0, 1), n=15, span=2.0, pi=DEFAULT_PI, B=None, separation="high"):
    """Conditional log-likelihood slice over two coefficients, others fixed at theta.

    Returns (grid_i, grid_j, loglik[n_j, n_i]). Not a profile likelihood.
    """
    i, j = pair
    if i == j:
        raise ValueError("slice needs two different coefficients")
    theta = np.asarray(theta, float)
    obj = Objective(x, y, pi=pi, B=B, separation=separation)
    gi = np.linspace(max(BOUNDS[0], theta[i] - span), min(BOUNDS[1], theta[i] + span), n)
    gj = np.linspace(max(BOUNDS[0], theta[j] - span), min(BOUNDS[1], theta[j] + span), n)
    ll = np.empty((n, n))
    for b, vj in enumerate(gj):
        for a, vi in enumerate(gi):
            th = theta.copy()
            th[i], th[j] = vi, vj
            ll[b, a] = -obj.nll(th)
    return gi, gj, ll

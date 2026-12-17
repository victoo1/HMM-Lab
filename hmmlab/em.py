"""Baum-Welch EM for a homogeneous categorical HMM (SPEC.md section 7.1).

Each iteration k runs Forward-Backward under the current parameters theta_k, records
the observed-data log likelihood l(theta_k), then sets theta_{k+1} from expected counts:

    pi_j    = gamma_1(j)                                   (if the initial distribution is learned)
    A[i, j] = sum_{t<T} xi_t(i, j) / sum_{t<T} gamma_t(i)
    B[j, m] = sum_{t: y_t = m} gamma_t(j) / sum_t gamma_t(j)

Rows whose expected count (denominator) is zero keep their previous values. EM
guarantees l(theta_{k+1}) >= l(theta_k); decreases larger than ``DECREASE_TOL`` are
reported, never clipped. Iteration stops when l(theta_k) - l(theta_{k-1}) < tol
(convergence) or at max_iter.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .forward import safe_log
from .inference import log_forward_backward, posteriors
from .model import HMM

DECREASE_TOL = 1e-8
ZERO_COUNT = 1e-300
MAX_EXHAUSTIVE_K = 7


@dataclass
class EMStart:
    start: int
    status: str  # "converged", "max_iter" or "failed"
    loglik: list  # l(theta_k) for k = 0, 1, ...
    params: list  # theta_k as dicts {pi, A, B} (same length as loglik)
    decreases: list = field(default_factory=list)  # [(k, l_k - l_{k-1})] beyond tolerance
    retained_rows: list = field(default_factory=list)  # [(k, "A"/"B", row)] kept due to zero counts
    message: str = ""

    @property
    def final_loglik(self) -> float:
        return self.loglik[-1] if self.loglik else -np.inf

    @property
    def final(self) -> dict:
        return self.params[-1]


@dataclass
class EMResult:
    best_start: int | None
    starts: list
    status: str

    @property
    def best(self) -> EMStart | None:
        return None if self.best_start is None else self.starts[self.best_start]


def _positive_init(rng, K, M):
    """Strictly positive random rows: half uniform + half Dirichlet(1)."""

    def rows(n, width):
        return 0.5 / width + 0.5 * rng.dirichlet(np.ones(width), size=n)

    return rows(1, K)[0], rows(K, K), rows(K, M)


def _em_one(y, K, M, rng_seed, max_iter, tol, learn_pi, pi_fixed, start_idx, init=None) -> EMStart:
    rng = np.random.default_rng(rng_seed)
    pi, A, B = _positive_init(rng, K, M) if init is None else (np.array(p, float) for p in init)
    if not learn_pi:
        pi = np.asarray(pi_fixed, float)
    T = y.size
    onehot = np.zeros((T, M))
    onehot[np.arange(T), y] = 1.0

    out = EMStart(start=start_idx, status="max_iter", loglik=[], params=[])
    for k in range(max_iter + 1):
        log_A = np.broadcast_to(safe_log(A), (T - 1, K, K))
        log_emit = safe_log(B[:, y].T)
        ll, la, lb = log_forward_backward(safe_log(pi), log_A, log_emit)
        out.params.append({"pi": pi.tolist(), "A": A.tolist(), "B": B.tolist()})
        out.loglik.append(float(ll))
        if not np.isfinite(ll):
            out.status = "failed"
            out.message = f"observed sequence has zero likelihood at iteration {k}"
            return out
        if k > 0:
            diff = ll - out.loglik[-2]
            if diff < -DECREASE_TOL:
                out.decreases.append((k, float(diff)))
            if abs(diff) < tol:
                out.status = "converged"
                out.message = f"|l_k - l_(k-1)| < {tol:g} at iteration {k}"
                return out
        if k == max_iter:
            out.message = f"reached max_iter={max_iter} without meeting tol={tol:g}"
            return out

        gamma, xi = posteriors(la, lb, log_A, log_emit, ll)
        new_pi = gamma[0] / gamma[0].sum() if learn_pi else pi
        new_A = A.copy()
        if T > 1:
            num = xi.sum(axis=0)
            den = gamma[:-1].sum(axis=0)
            for i in range(K):
                if den[i] > ZERO_COUNT:
                    new_A[i] = num[i] / num[i].sum()
                else:
                    out.retained_rows.append((k + 1, "A", i))
        else:
            out.retained_rows.extend((k + 1, "A", i) for i in range(K))
        new_B = B.copy()
        num_b = gamma.T @ onehot
        den_b = gamma.sum(axis=0)
        for j in range(K):
            if den_b[j] > ZERO_COUNT:
                new_B[j] = num_b[j] / num_b[j].sum()
            else:
                out.retained_rows.append((k + 1, "B", j))
        pi, A, B = new_pi, new_A, new_B
    return out


def fit_em(y, K=2, M=None, n_starts=3, max_iter=200, tol=1e-6, seed=0, learn_pi=True, pi_fixed=None,
           inits=None) -> EMResult:
    """Multi-start Baum-Welch. Start s uses SeedSequence(seed, spawn_key=(s,)).

    ``inits`` optionally supplies explicit (pi, A, B) starting values per start (tests).
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.size < 1:
        raise ValueError("observations must be a non-empty 1-D sequence")
    if not np.issubdtype(y.dtype, np.integer):
        if not np.all(np.isfinite(y)) or np.any(y != np.round(y)):
            raise ValueError("observations must be integers")
    y = y.astype(int)
    M = int(y.max()) + 1 if M is None else int(M)
    if np.any(y < 0) or np.any(y >= M):
        raise ValueError(f"observations must be in 0..{M - 1}")
    if K < 1 or M < 1 or n_starts < 1 or max_iter < 0 or tol <= 0:
        raise ValueError("K, M and n_starts must be >= 1, max_iter >= 0 and tol > 0")
    if not learn_pi:
        if pi_fixed is None:
            raise ValueError("pi_fixed is required when the initial distribution is not learned")
        pf = np.asarray(pi_fixed, float)
        if pf.shape != (K,) or np.any(pf < 0) or not np.isclose(pf.sum(), 1.0):
            raise ValueError("pi_fixed must be a probability vector of length K")

    starts = []
    for s in range(n_starts):
        init = None if inits is None else inits[s]
        starts.append(_em_one(y, K, M, np.random.SeedSequence(seed, spawn_key=(s,)), max_iter, tol, learn_pi,
                              pi_fixed, s, init))
    ok = [s for s in starts if s.status != "failed"]
    if not ok:
        return EMResult(None, starts, "failed")
    best = max(ok, key=lambda s: s.final_loglik)
    return EMResult(best.start, starts, best.status)


def model_from_params(p: dict) -> HMM:
    return HMM(pi=np.array(p["pi"]), A=np.array(p["A"]), B=np.array(p["B"]))


# ------------------------------------------------------------ label switching

def alignment_cost(A_est, B_est, A_true, B_true, perm) -> float:
    """Squared Frobenius discrepancy after relabelling: estimated state perm[k] <-> true state k."""
    perm = np.asarray(perm)
    return float(np.sum((B_est[perm] - B_true) ** 2) + np.sum((A_est[np.ix_(perm, perm)] - A_true) ** 2))


def align_states(A_est, B_est, A_true, B_true) -> np.ndarray:
    """Permutation minimizing ``alignment_cost``; exhaustive for K <= 7.

    For larger K, Hungarian assignment on emission-row squared distances only
    (transition discrepancy is not separable across states).
    Uses truth only after fitting, for display and evaluation.
    """
    A_est, B_est, A_true, B_true = (np.asarray(a, float) for a in (A_est, B_est, A_true, B_true))
    K = B_true.shape[0]
    if K <= MAX_EXHAUSTIVE_K:
        best = min(itertools.permutations(range(K)), key=lambda p: alignment_cost(A_est, B_est, A_true, B_true, p))
        return np.array(best)
    cost = ((B_true[:, None, :] - B_est[None, :, :]) ** 2).sum(axis=2)  # [true k, est l]
    _, cols = linear_sum_assignment(cost)
    return cols


def apply_alignment(params: dict, perm) -> dict:
    perm = np.asarray(perm)
    pi, A, B = (np.asarray(params[k]) for k in ("pi", "A", "B"))
    return {"pi": pi[perm].tolist(), "A": A[np.ix_(perm, perm)].tolist(), "B": B[perm].tolist()}


def relabel_path(path, perm):
    """Map estimated-state labels to aligned (true) labels: est state perm[k] becomes k."""
    inv = np.empty(len(perm), dtype=int)
    inv[np.asarray(perm)] = np.arange(len(perm))
    return inv[np.asarray(path)]

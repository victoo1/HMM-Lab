"""Log-space Forward algorithm.

a_1(j) = log pi_j + e_1(j)
a_t(j) = e_t(j) + LSE_i [ a_{t-1}(i) + log A_{t-1}[i, j] ]
loglik = LSE_j a_T(j)

where e_t(j) = log P(Y_t = y_t | S_t = j) and log 0 = -inf.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import HMM


def lse(a, axis=None):
    """Stable log-sum-exp; returns -inf (no warning) when every term is -inf.

    Equivalent to scipy.special.logsumexp for inputs without +inf, but much faster
    on the tiny arrays used inside the recursions (SciPy's version costs ~0.6 ms
    per call here; see docs/agent-notebook.md).
    """
    # np.logaddexp is the stable pairwise form max + log1p(exp(-|x - y|)) and returns
    # -inf for (-inf, -inf) without warnings; its ufunc reduce is one C-level call.
    a = np.asarray(a, dtype=float)
    if axis is None:
        return float(np.logaddexp.reduce(a.ravel())) if a.size else float("-inf")
    return np.logaddexp.reduce(a, axis=axis)


def safe_log(x) -> np.ndarray:
    """Natural log with log(0) = -inf and no warning."""
    with np.errstate(divide="ignore"):
        return np.log(np.asarray(x, dtype=float))


@dataclass(frozen=True)
class ForwardTrace:
    """Everything the UI needs to explain a Forward step.

    Arrays use zero-based time offsets: index t is UI time t+1.
    """

    log_alpha: np.ndarray  # (T, K): a_t(j) = log P(y_{1:t}, S_t = j)
    log_emit: np.ndarray  # (T, K): e_t(j)
    candidates: np.ndarray  # (T, K, K): [t, i, j] = a_{t-1}(i) + log A_{t-1}[i, j]; row t=0 is -inf (unused)
    log_norm: np.ndarray  # (T,): LSE_j a_t(j) = log P(y_{1:t})
    loglik: float  # log P(y_{1:T}); -inf if the sequence is impossible
    filtered: np.ndarray  # (T, K): P(S_t = j | y_{1:t}); rows are 0 where undefined
    filtered_defined: np.ndarray  # (T,) bool: False where the prefix has zero likelihood


def _log_emissions(model: HMM, y: np.ndarray) -> np.ndarray:
    return safe_log(model.B[:, y].T)  # (T, K)


def forward(model: HMM, y) -> ForwardTrace:
    """Run the Forward algorithm and return a full trace."""
    y = model.check_observations(y)
    T, K = y.size, model.n_states
    log_A = safe_log(model.transitions(T))  # (T-1, K, K)
    log_emit = _log_emissions(model, y)

    log_alpha = np.empty((T, K))
    candidates = np.full((T, K, K), -np.inf)
    log_alpha[0] = safe_log(model.pi) + log_emit[0]
    for t in range(1, T):
        candidates[t] = log_alpha[t - 1][:, None] + log_A[t - 1]
        log_alpha[t] = log_emit[t] + lse(candidates[t], axis=0)

    log_norm = lse(log_alpha, axis=1)
    filtered_defined = np.isfinite(log_norm)
    filtered = np.zeros((T, K))
    filtered[filtered_defined] = np.exp(
        log_alpha[filtered_defined] - log_norm[filtered_defined, None]
    )
    return ForwardTrace(
        log_alpha=log_alpha,
        log_emit=log_emit,
        candidates=candidates,
        log_norm=log_norm,
        loglik=float(log_norm[-1]),
        filtered=filtered,
        filtered_defined=filtered_defined,
    )


def forward_loglik(model: HMM, y) -> float:
    """Likelihood-only Forward pass (no trace); intended for optimization."""
    y = model.check_observations(y)
    T = y.size
    log_A = safe_log(model.transitions(T))
    log_emit = _log_emissions(model, y)
    a = safe_log(model.pi) + log_emit[0]
    for t in range(1, T):
        a = log_emit[t] + lse(a[:, None] + log_A[t - 1], axis=0)
    return float(lse(a))

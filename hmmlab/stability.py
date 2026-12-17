"""Naive probability-space Forward versus stable log-space Forward (SPEC.md section 6).

The naive recursion multiplies probabilities directly:
    alpha_1(j) = pi_j * B[j, y_1],   alpha_t(j) = B[j, y_t] * sum_i alpha_{t-1}(i) A_{t-1}[i, j]
and P(y_{1:t}) = sum_j alpha_t(j). For long sequences this product drops below the
smallest positive double (~4.9e-324) and becomes 0.0 although the true likelihood is
positive: numerical underflow. A mathematical zero is different: the log-space
recursion returns exactly -inf because some factor is exactly 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forward import forward, lse
from .model import HMM

TINY = np.finfo(float).tiny  # smallest normal double, ~2.2e-308
LN10 = np.log(10.0)


@dataclass(frozen=True)
class StabilityResult:
    naive_prefix: np.ndarray  # (T,) naive P(y_{1:t}) in float64, possibly 0.0 by underflow
    log_prefix: np.ndarray  # (T,) stable log P(y_{1:t}); -inf only for mathematical zero
    naive_log_prefix: np.ndarray  # (T,) log of the naive value (-inf where it is 0.0)
    first_subnormal: int | None  # first offset where 0 < naive < tiny (precision is being lost)
    first_underflow: int | None  # first offset where naive == 0 but log-space is finite
    first_impossible: int | None  # first offset where log-space is -inf (true zero)
    agree_until: int  # number of leading times where naive and stable agree within rtol


def naive_forward_prefix(model: HMM, y) -> np.ndarray:
    y = model.check_observations(y)
    T = y.size
    A = model.transitions(T)
    out = np.empty(T)
    with np.errstate(under="ignore"):
        alpha = model.pi * model.B[:, y[0]]
        out[0] = alpha.sum()
        for t in range(1, T):
            alpha = model.B[:, y[t]] * (alpha @ A[t - 1])
            out[t] = alpha.sum()
    return out


def compare(model: HMM, y, rtol: float = 1e-9) -> StabilityResult:
    naive = naive_forward_prefix(model, y)
    log_prefix = forward(model, y).log_norm
    with np.errstate(divide="ignore"):
        naive_log = np.log(naive)
    finite = np.isfinite(log_prefix)

    def first(mask):
        idx = np.flatnonzero(mask)
        return int(idx[0]) if idx.size else None

    both = finite & np.isfinite(naive_log)
    close = np.isneginf(naive_log) & np.isneginf(log_prefix)  # agreeing mathematical zeros
    # compare only where both are finite (avoids -inf - -inf = NaN)
    close[both] = np.abs(naive_log[both] - log_prefix[both]) <= rtol * np.maximum(1.0, np.abs(log_prefix[both]))
    agree_until = int(np.argmin(close)) if not close.all() else close.size
    return StabilityResult(
        naive_prefix=naive,
        log_prefix=log_prefix,
        naive_log_prefix=naive_log,
        first_subnormal=first((naive > 0) & (naive < TINY)),
        first_underflow=first((naive == 0) & finite),
        first_impossible=first(~finite),
        agree_until=agree_until,
    )


def lse_example(values) -> dict:
    """Worked log-sum-exp example: naive log(sum(exp(v))) versus the shifted form."""
    v = np.asarray(values, dtype=float)
    m = float(np.max(v))
    with np.errstate(under="ignore", over="ignore", divide="ignore"):
        naive_terms = np.exp(v)
        naive_sum = float(naive_terms.sum())
        naive = float(np.log(naive_sum)) if naive_sum > 0 else float("-inf")
        shifted = np.exp(v - m) if np.isfinite(m) else np.zeros_like(v)
    return {
        "values": v.tolist(),
        "max": m,
        "naive_terms": naive_terms.tolist(),
        "naive_sum": naive_sum,
        "naive_result": naive,
        "shifted_terms": shifted.tolist(),
        "shifted_sum": float(shifted.sum()),
        "stable_result": float(lse(v)),
    }

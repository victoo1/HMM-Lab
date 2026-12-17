"""Backward, Smoothing and Viterbi in natural-log space (SPEC.md section 4).

Conventions match ``forward.py``: arrays use zero-based time offsets, so index t is
UI time t+1, and ``log A[t, i, j] = log P(S_{t+1} = j | S_t = i)`` for the
transition leaving offset t.

b_T(i) = 0
b_t(i) = LSE_j [ log A_t[i, j] + e_{t+1}(j) + b_{t+1}(j) ]
gamma_t(j) = exp( a_t(j) + b_t(j) - LSE_k [a_t(k) + b_t(k)] )
delta_1(j) = log pi_j + e_1(j)
delta_t(j) = e_t(j) + max_i [ delta_{t-1}(i) + log A_{t-1}[i, j] ]   (lowest index on ties)

Impossible complete sequences (log P(y) = -inf) have undefined smoothing and no decoded
path. Unreachable Viterbi nodes (delta = -inf) have no predecessor pointer (-1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .forward import ForwardTrace, _log_emissions, forward, lse, safe_log
from .model import HMM

NO_POINTER = -1


# ----------------------------------------------------------------- Backward

@dataclass(frozen=True)
class BackwardTrace:
    log_beta: np.ndarray  # (T, K): b_t(i) = log P(y_{t+1:T} | S_t = i)
    terms: np.ndarray  # (T, K, K): [t, i, j] = log A_t[i,j] + e_{t+1}(j) + b_{t+1}(j); row T-1 is -inf (unused)
    loglik: float  # LSE_j [log pi_j + e_1(j) + b_1(j)]; equals the Forward log likelihood


def backward(model: HMM, y) -> BackwardTrace:
    y = model.check_observations(y)
    T, K = y.size, model.n_states
    log_A = safe_log(model.transitions(T))
    log_emit = _log_emissions(model, y)

    log_beta = np.empty((T, K))
    terms = np.full((T, K, K), -np.inf)
    log_beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        terms[t] = log_A[t] + (log_emit[t + 1] + log_beta[t + 1])[None, :]
        log_beta[t] = lse(terms[t], axis=1)
    loglik = float(lse(safe_log(model.pi) + log_emit[0] + log_beta[0]))
    return BackwardTrace(log_beta=log_beta, terms=terms, loglik=loglik)


# ---------------------------------------------------------------- Smoothing

@dataclass(frozen=True)
class SmoothingResult:
    log_joint: np.ndarray  # (T, K): a_t(j) + b_t(j) = log P(y_{1:T}, S_t = j)
    log_norm: np.ndarray  # (T,): LSE_j of log_joint (= loglik at every t)
    smoothed: np.ndarray  # (T, K): P(S_t = j | y_{1:T}); zeros if undefined
    defined: bool  # False if the complete sequence is impossible


def smoothing(fwd: ForwardTrace, bwd: BackwardTrace) -> SmoothingResult:
    log_joint = fwd.log_alpha + bwd.log_beta
    log_norm = lse(log_joint, axis=1)
    defined = bool(np.isfinite(fwd.loglik))
    smoothed = np.zeros_like(log_joint)
    if defined:
        smoothed = np.exp(log_joint - log_norm[:, None])
    return SmoothingResult(log_joint=log_joint, log_norm=log_norm, smoothed=smoothed, defined=defined)


# ------------------------------------------------------------------ Viterbi

@dataclass(frozen=True)
class ViterbiTrace:
    log_delta: np.ndarray  # (T, K): best log score of a path ending in state j at t
    candidates: np.ndarray  # (T, K, K): [t, i, j] = delta_{t-1}(i) + log A_{t-1}[i, j]; row 0 -inf
    pointers: np.ndarray  # (T, K) int: argmax predecessor, NO_POINTER at t=0 or unreachable
    best_score: float  # max_j delta_T(j); -inf if impossible
    path: np.ndarray | None  # (T,) decoded states, or None if the sequence is impossible


def viterbi(model: HMM, y) -> ViterbiTrace:
    y = model.check_observations(y)
    T, K = y.size, model.n_states
    log_A = safe_log(model.transitions(T))
    log_emit = _log_emissions(model, y)

    log_delta = np.empty((T, K))
    candidates = np.full((T, K, K), -np.inf)
    pointers = np.full((T, K), NO_POINTER, dtype=int)
    log_delta[0] = safe_log(model.pi) + log_emit[0]
    for t in range(1, T):
        candidates[t] = log_delta[t - 1][:, None] + log_A[t - 1]
        best_prev = np.argmax(candidates[t], axis=0)  # first maximum = lowest index on ties
        best = candidates[t][best_prev, np.arange(K)]
        log_delta[t] = log_emit[t] + best
        reachable = np.isfinite(log_delta[t])
        pointers[t, reachable] = best_prev[reachable]

    best_score = float(np.max(log_delta[T - 1]))
    path = None
    if np.isfinite(best_score):
        path = np.empty(T, dtype=int)
        path[T - 1] = int(np.argmax(log_delta[T - 1]))
        for t in range(T - 1, 0, -1):
            path[t - 1] = pointers[t, path[t]]
    return ViterbiTrace(
        log_delta=log_delta, candidates=candidates, pointers=pointers, best_score=best_score, path=path
    )


# ------------------------------------------------ fast core for EM / fitting

def _log_matmul(X, Y):
    """Batched (log-sum-exp, +) matrix product: out[n,i,k] = LSE_j X[n,i,j] + Y[n,j,k].

    Accumulates over j with elementwise logaddexp (faster than a strided reduce).
    """
    out = X[:, :, 0, None] + Y[:, None, 0, :]
    for j in range(1, X.shape[2]):
        out = np.logaddexp(out, X[:, :, j, None] + Y[:, None, j, :])
    return out


def _log_prefix_scan(M):
    """Inclusive prefix products P[t] = M[0] (x) M[1] (x) ... (x) M[t] (Hillis-Steele, log2 depth)."""
    P = M.copy()
    d = 1
    while d < P.shape[0]:
        P[d:] = _log_matmul(P[:-d], P[d:])
        d *= 2
    return P


def _log_suffix_scan(M):
    """Inclusive suffix products S[t] = M[t] (x) M[t+1] (x) ... (x) M[-1]."""
    S = M.copy()
    d = 1
    while d < S.shape[0]:
        S[:-d] = _log_matmul(S[:-d], S[d:])
        d *= 2
    return S


def log_forward_backward(log_pi: np.ndarray, log_A: np.ndarray, log_emit: np.ndarray):
    """Trace-free Forward-Backward on log parameters via parallel prefix scans.

    log_pi (K,), log_A (T-1, K, K), log_emit (T, K).
    Returns (loglik, log_alpha, log_beta). Used by EM and the covariate gradient.

    With M_t[i, j] = log A_{t-1}[i, j] + e_t(j), the Forward message is
    a_t = a_1 (x) M_1 (x) ... (x) M_t and the Backward message is
    b_t(i) = LSE_j (M_{t+1} (x) ... (x) M_{T-1})[i, j], where (x) is the
    (log-sum-exp, +) matrix product. Both are computed with O(log T) vectorized
    steps instead of a T-step Python loop; results equal the sequential recursions
    (``log_forward_backward_loop``) up to floating-point rounding (tested).
    """
    T, K = log_emit.shape
    log_alpha = np.empty((T, K))
    log_beta = np.zeros((T, K))
    log_alpha[0] = log_pi + log_emit[0]
    if T > 1:
        M = log_A + log_emit[1:, None, :]  # (T-1, K, K)
        P = _log_prefix_scan(M)
        log_alpha[1:] = np.logaddexp.reduce(log_alpha[0][None, :, None] + P, axis=1)
        S = _log_suffix_scan(M)
        log_beta[:-1] = np.logaddexp.reduce(S, axis=2)
    loglik = float(np.logaddexp.reduce(log_alpha[T - 1]))
    return loglik, log_alpha, log_beta


def log_forward_backward_loop(log_pi: np.ndarray, log_A: np.ndarray, log_emit: np.ndarray):
    """Sequential reference implementation of ``log_forward_backward``."""
    T, K = log_emit.shape
    log_alpha = np.empty((T, K))
    log_beta = np.empty((T, K))
    log_alpha[0] = log_pi + log_emit[0]
    for t in range(1, T):
        log_alpha[t] = log_emit[t] + lse(log_alpha[t - 1][:, None] + log_A[t - 1], axis=0)
    log_beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = lse(log_A[t] + (log_emit[t + 1] + log_beta[t + 1])[None, :], axis=1)
    loglik = float(lse(log_alpha[T - 1]))
    return loglik, log_alpha, log_beta


def log_forward_loglik(log_pi: np.ndarray, log_A: np.ndarray, log_emit: np.ndarray) -> float:
    """Likelihood-only Forward on log parameters (no trace)."""
    a = log_pi + log_emit[0]
    for t in range(1, log_emit.shape[0]):
        a = log_emit[t] + lse(a[:, None] + log_A[t - 1], axis=0)
    return float(lse(a))


def posteriors(log_alpha, log_beta, log_A, log_emit, loglik):
    """Return gamma (T, K) and xi (T-1, K, K) for a possible sequence (finite loglik)."""
    gamma = np.exp(log_alpha + log_beta - loglik)
    log_xi = (
        log_alpha[:-1, :, None]
        + log_A
        + (log_emit[1:] + log_beta[1:])[:, None, :]
        - loglik
    )
    xi = np.exp(log_xi)
    return gamma, xi


def infer_all(model: HMM, y) -> dict:
    """Run all four algorithms on one model/sequence."""
    fwd = forward(model, y)
    bwd = backward(model, y)
    return {"forward": fwd, "backward": bwd, "smoothing": smoothing(fwd, bwd), "viterbi": viterbi(model, y)}

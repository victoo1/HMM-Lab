"""HMM parameter containers and validation.

Conventions (see SPEC.md, "Statistical contract"):
- Python arrays use zero-based time offsets; the UI shows times 1..T.
- ``A[t, i, j] = P(S_{t+1} = j | S_t = i)`` is the transition leaving time t.
  A homogeneous model passes a single K x K matrix instead.
- ``B[j, m] = P(Y = m | S = j)`` is a K x M emission matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROW_SUM_TOL = 1e-8


def _check_prob_array(name: str, arr: np.ndarray) -> None:
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if np.any(arr < 0) or np.any(arr > 1):
        raise ValueError(f"{name} entries must lie in [0, 1]")
    sums = arr.sum(axis=-1)
    if not np.allclose(sums, 1.0, rtol=0.0, atol=ROW_SUM_TOL):
        raise ValueError(f"{name} rows must sum to 1 (got sums {sums})")


@dataclass(frozen=True)
class HMM:
    """A discrete HMM with K hidden states and M observation symbols."""

    pi: np.ndarray  # (K,)
    A: np.ndarray  # (K, K) homogeneous or (T-1, K, K) time-varying
    B: np.ndarray  # (K, M)
    # Optional exact log transitions, same shape as A. Supplied when the transitions
    # are computed in log space (covariate model), so that probabilities too small for
    # float64 (e.g. exp(-1000)) stay possible events in inference instead of log(0).
    log_A: np.ndarray | None = None

    def __post_init__(self) -> None:
        pi = np.asarray(self.pi, dtype=float)
        A = np.asarray(self.A, dtype=float)
        B = np.asarray(self.B, dtype=float)

        if pi.ndim != 1 or pi.size < 1:
            raise ValueError("pi must be a non-empty 1-D array")
        K = pi.size
        if B.ndim != 2 or B.shape[0] != K or B.shape[1] < 1:
            raise ValueError(f"B must have shape (K={K}, M), got {B.shape}")
        if A.ndim == 2:
            if A.shape != (K, K):
                raise ValueError(f"homogeneous A must have shape ({K}, {K}), got {A.shape}")
        elif A.ndim == 3:
            if A.shape[1:] != (K, K):
                raise ValueError(f"time-varying A must have shape (T-1, {K}, {K}), got {A.shape}")
        else:
            raise ValueError("A must be K x K or (T-1) x K x K")

        _check_prob_array("pi", pi)
        _check_prob_array("A", A)
        _check_prob_array("B", B)

        if self.log_A is not None:
            log_A = np.asarray(self.log_A, dtype=float)
            if log_A.shape != A.shape:
                raise ValueError(f"log_A must have the same shape as A {A.shape}, got {log_A.shape}")
            if np.any(np.isnan(log_A)) or np.any(log_A == np.inf) or np.any(log_A > 0):
                raise ValueError("log_A entries must be log probabilities in [-inf, 0]")
            row_lse = np.logaddexp.reduce(log_A, axis=-1)
            if not np.allclose(row_lse, 0.0, rtol=0.0, atol=ROW_SUM_TOL):
                raise ValueError("log_A rows must log-sum-exp to 0")
            with np.errstate(under="ignore"):
                if not np.allclose(np.exp(log_A), A, rtol=0.0, atol=ROW_SUM_TOL):
                    raise ValueError("log_A must equal log(A)")
            object.__setattr__(self, "log_A", log_A)

        # Store validated float copies (frozen dataclass, so bypass __setattr__).
        object.__setattr__(self, "pi", pi)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "B", B)

    @property
    def n_states(self) -> int:
        return self.pi.size

    @property
    def n_symbols(self) -> int:
        return self.B.shape[1]

    @property
    def time_varying(self) -> bool:
        return self.A.ndim == 3

    def transitions(self, T: int) -> np.ndarray:
        """Return transition matrices as a (T-1, K, K) array for a length-T sequence."""
        if T < 1:
            raise ValueError("sequence length T must be at least 1")
        if self.time_varying:
            if self.A.shape[0] != T - 1:
                raise ValueError(
                    f"time-varying A has {self.A.shape[0]} transitions but T-1 = {T - 1}"
                )
            return self.A
        return np.broadcast_to(self.A, (T - 1, self.n_states, self.n_states))

    def log_transitions(self, T: int) -> np.ndarray:
        """Return log transition matrices as a (T-1, K, K) array.

        Uses the stored exact ``log_A`` when present; otherwise log(A) with log 0 = -inf.
        """
        A = self.transitions(T)
        if self.log_A is None:
            with np.errstate(divide="ignore"):
                return np.log(A)
        if self.time_varying:
            return self.log_A
        return np.broadcast_to(self.log_A, (T - 1, self.n_states, self.n_states))

    def check_observations(self, y) -> np.ndarray:
        """Validate an observation sequence and return it as an int array."""
        y_arr = np.asarray(y)
        if y_arr.ndim != 1 or y_arr.size < 1:
            raise ValueError("observations must be a non-empty 1-D sequence")
        if not np.issubdtype(y_arr.dtype, np.integer):
            if not np.all(np.isfinite(y_arr)) or np.any(y_arr != np.round(y_arr)):
                raise ValueError("observations must be integers")
            y_arr = y_arr.astype(int)
        if np.any(y_arr < 0) or np.any(y_arr >= self.n_symbols):
            raise ValueError(f"observations must be in 0..{self.n_symbols - 1}")
        return y_arr.astype(int)


def two_state_binary(p_init1: float, switch: tuple[float, float], emit1: tuple[float, float]) -> HMM:
    """Build the UI's two-state binary HMM from its scalar parameters.

    p_init1: P(S_1 = 1).
    switch:  (P(switch | state 0), P(switch | state 1)) = (A[0,1], A[1,0]).
    emit1:   (P(Y=1 | S=0), P(Y=1 | S=1)).
    Complementary probabilities are derived here.
    """
    s01, s10 = switch
    e0, e1 = emit1
    pi = np.array([1.0 - p_init1, p_init1])
    A = np.array([[1.0 - s01, s01], [s10, 1.0 - s10]])
    B = np.array([[1.0 - e0, e0], [1.0 - e1, e1]])
    return HMM(pi=pi, A=A, B=B)


# Example preset from SPEC.md (no ground-truth states).
PRESET_MODEL = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
PRESET_OBS = np.array([0, 1, 1, 1, 1])

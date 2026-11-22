"""Reproducible HMM simulation."""

from __future__ import annotations

import numpy as np

from .model import HMM


def simulate(model: HMM, T: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw hidden states and observations of length T.

    Order of draws: S_1 ~ pi, Y_1 | S_1, then for each t, S_{t+1} from row S_t of
    A_t followed by Y_{t+1} | S_{t+1}. The same seed always gives the same output.

    Returns (states, observations), both int arrays of length T.
    """
    if not isinstance(T, (int, np.integer)) or isinstance(T, bool) or T < 1:
        raise ValueError("T must be a positive integer")
    T = int(T)
    A = model.transitions(T)
    rng = np.random.default_rng(seed)
    K, M = model.n_states, model.n_symbols

    states = np.empty(T, dtype=int)
    obs = np.empty(T, dtype=int)
    states[0] = rng.choice(K, p=model.pi)
    obs[0] = rng.choice(M, p=model.B[states[0]])
    for t in range(1, T):
        states[t] = rng.choice(K, p=A[t - 1, states[t - 1]])
        obs[t] = rng.choice(M, p=model.B[states[t]])
    return states, obs

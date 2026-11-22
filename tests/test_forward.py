"""Forward algorithm checked against brute-force enumeration of hidden paths."""

import itertools

import numpy as np
import pytest

from hmmlab import HMM, PRESET_MODEL, PRESET_OBS, forward, forward_loglik, simulate, two_state_binary


def brute_force_prefix(model: HMM, y):
    """P(y_{1:t}, S_t = j) for every t, j by summing over all hidden paths.

    Computed in ordinary probability space, independently of the Forward code.
    """
    y = list(y)
    T, K = len(y), model.n_states
    A = model.A if model.A.ndim == 3 else np.repeat(model.A[None], max(T - 1, 0), axis=0)
    out = np.zeros((T, K))
    for t in range(1, T + 1):
        for path in itertools.product(range(K), repeat=t):
            p = model.pi[path[0]] * model.B[path[0], y[0]]
            for s in range(1, t):
                p *= A[s - 1, path[s - 1], path[s]] * model.B[path[s], y[s]]
            out[t - 1, path[-1]] += p
    return out


def assert_log_matches(log_values, probs):
    """log_values must equal log(probs), with -inf exactly where probs == 0."""
    zero = probs == 0
    assert np.all(np.isneginf(log_values[zero]))
    np.testing.assert_allclose(log_values[~zero], np.log(probs[~zero]), rtol=1e-10, atol=1e-12)


def random_model(rng, K=2, M=2, time_varying_T=None):
    pi = rng.dirichlet(np.ones(K))
    B = rng.dirichlet(np.ones(M), size=K)
    if time_varying_T is None:
        A = rng.dirichlet(np.ones(K), size=K)
    else:
        A = rng.dirichlet(np.ones(K), size=(time_varying_T - 1, K))
    return HMM(pi=pi, A=A, B=B)


# ---------------------------------------------------------------- enumeration

@pytest.mark.parametrize("T", range(1, 9))
def test_forward_matches_enumeration_random_two_state(T):
    rng = np.random.default_rng(100 + T)
    for _ in range(5):
        model = random_model(rng)
        y = rng.integers(0, 2, size=T)
        trace = forward(model, y)
        prefix = brute_force_prefix(model, y)

        assert_log_matches(trace.log_alpha, prefix)
        assert trace.loglik == pytest.approx(np.log(prefix[-1].sum()), rel=1e-10)
        np.testing.assert_allclose(trace.filtered, prefix / prefix.sum(axis=1, keepdims=True))
        assert forward_loglik(model, y) == pytest.approx(trace.loglik, rel=1e-12)


def test_forward_matches_enumeration_preset():
    trace = forward(PRESET_MODEL, PRESET_OBS)
    prefix = brute_force_prefix(PRESET_MODEL, PRESET_OBS)
    assert_log_matches(trace.log_alpha, prefix)
    assert trace.loglik == pytest.approx(np.log(prefix[-1].sum()), rel=1e-12)


def test_forward_matches_enumeration_three_states_three_symbols():
    rng = np.random.default_rng(7)
    model = random_model(rng, K=3, M=3)
    y = rng.integers(0, 3, size=5)
    assert_log_matches(forward(model, y).log_alpha, brute_force_prefix(model, y))


def test_forward_matches_enumeration_time_varying():
    rng = np.random.default_rng(11)
    T = 6
    model = random_model(rng, time_varying_T=T)
    y = rng.integers(0, 2, size=T)
    trace = forward(model, y)
    assert_log_matches(trace.log_alpha, brute_force_prefix(model, y))


def test_time_varying_with_identical_matrices_equals_homogeneous():
    rng = np.random.default_rng(12)
    hom = random_model(rng)
    T = 7
    tv = HMM(pi=hom.pi, A=np.repeat(hom.A[None], T - 1, axis=0), B=hom.B)
    y = rng.integers(0, 2, size=T)
    np.testing.assert_array_equal(forward(hom, y).log_alpha, forward(tv, y).log_alpha)


# ------------------------------------------------------ candidate scores (trace)

def test_candidates_reconstruct_interior_step():
    trace = forward(PRESET_MODEL, PRESET_OBS)
    log_A = np.log(PRESET_MODEL.A)
    t = 2  # UI time 3
    for j in range(2):
        cands = [trace.log_alpha[t - 1, i] + log_A[i, j] for i in range(2)]
        np.testing.assert_allclose(trace.candidates[t, :, j], cands)
        expected = trace.log_emit[t, j] + np.logaddexp(*cands)
        assert trace.log_alpha[t, j] == pytest.approx(expected)


def test_t1_is_initialization_only():
    trace = forward(PRESET_MODEL, [1])
    expected = np.log(PRESET_MODEL.pi) + np.log(PRESET_MODEL.B[:, 1])
    np.testing.assert_allclose(trace.log_alpha[0], expected)
    assert np.all(np.isneginf(trace.candidates[0]))
    assert trace.loglik == pytest.approx(np.log(0.5 * 0.2 + 0.5 * 0.8))


# --------------------------------------------- deterministic / impossible cases

def test_deterministic_model_with_zeros_matches_enumeration():
    # State 0 always emits 0 and never leaves; state 1 always emits 1.
    model = two_state_binary(0.0, (0.0, 1.0), (0.0, 1.0))
    y = [0, 0, 0, 0]
    with np.errstate(all="raise"):
        trace = forward(model, y)
    assert_log_matches(trace.log_alpha, brute_force_prefix(model, y))
    assert trace.loglik == 0.0
    assert not np.any(np.isnan(trace.log_alpha))


def test_impossible_observation_gives_neg_inf_without_nan():
    model = two_state_binary(0.0, (0.0, 1.0), (0.0, 1.0))  # stuck in state 0, emits only 0
    y = [0, 0, 1, 0]
    with np.errstate(all="raise"):
        trace = forward(model, y)
    assert np.isneginf(trace.loglik)
    assert np.isneginf(forward_loglik(model, y))
    assert list(trace.filtered_defined) == [True, True, False, False]
    for arr in (trace.log_alpha, trace.filtered, trace.log_norm, trace.candidates):
        assert not np.any(np.isnan(arr))
    np.testing.assert_array_equal(trace.filtered[2:], 0.0)


def test_long_sequence_loglik_is_finite():
    model = two_state_binary(0.3, (0.05, 0.2), (0.1, 0.9))
    _, y = simulate(model, 5000, seed=1)
    ll = forward_loglik(model, y)
    assert np.isfinite(ll)
    assert ll < -100  # would underflow to 0 in probability space


# ---------------------------------------------------------------- simulation

def test_simulation_is_reproducible_with_seed():
    model = two_state_binary(0.5, (0.1, 0.3), (0.2, 0.8))
    s1, y1 = simulate(model, 30, seed=615)
    s2, y2 = simulate(model, 30, seed=615)
    np.testing.assert_array_equal(s1, s2)
    np.testing.assert_array_equal(y1, y2)
    s3, y3 = simulate(model, 30, seed=616)
    assert not (np.array_equal(s1, s3) and np.array_equal(y1, y3))
    assert set(np.unique(s1)) <= {0, 1} and set(np.unique(y1)) <= {0, 1}


def test_simulation_deterministic_model():
    model = two_state_binary(1.0, (0.0, 1.0), (0.0, 1.0))  # 1 -> 0 -> 0 ...
    s, y = simulate(model, 5, seed=0)
    np.testing.assert_array_equal(s, [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(y, s)


def test_simulation_frequencies_roughly_match_model():
    model = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
    s, y = simulate(model, 20000, seed=3)
    switches = np.mean(s[1:] != s[:-1])
    assert switches == pytest.approx(0.1, abs=0.01)
    assert np.mean(y[s == 1]) == pytest.approx(0.8, abs=0.02)


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(pi=[0.6, 0.6], A=np.eye(2), B=np.eye(2)),  # pi row sum
        dict(pi=[0.5, 0.5], A=[[1.2, -0.2], [0, 1]], B=np.eye(2)),  # out of range
        dict(pi=[0.5, 0.5], A=[[np.nan, 1], [0, 1]], B=np.eye(2)),  # non-finite
        dict(pi=[0.5, 0.5], A=np.eye(3), B=np.eye(2)),  # A shape
        dict(pi=[0.5, 0.5], A=np.eye(2), B=np.ones((3, 2)) / 2),  # B shape
    ],
)
def test_invalid_model_rejected(kwargs):
    with pytest.raises(ValueError):
        HMM(**kwargs)


@pytest.mark.parametrize("y", [[], [0, 2], [-1], [0.5], [[0, 1]]])
def test_invalid_observations_rejected(y):
    with pytest.raises(ValueError):
        forward(PRESET_MODEL, y)


def test_time_varying_length_mismatch_rejected():
    model = HMM(pi=[0.5, 0.5], A=np.repeat(np.eye(2)[None], 3, axis=0), B=np.eye(2))
    with pytest.raises(ValueError):
        forward(model, [0, 0])

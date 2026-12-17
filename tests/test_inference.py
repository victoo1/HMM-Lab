"""Backward, Smoothing and Viterbi checked against exhaustive path enumeration.

The oracle enumerates every hidden path in ordinary probability space and shares no
code with the recursions under test.
"""

import itertools

import numpy as np
import pytest

from hmmlab import HMM, PRESET_MODEL, PRESET_OBS, forward, two_state_binary
from hmmlab.inference import (
    NO_POINTER,
    backward,
    infer_all,
    log_forward_backward,
    log_forward_loglik,
    posteriors,
    smoothing,
    viterbi,
)


def path_probs(model: HMM, y):
    """Dict path -> P(path, y) over all K^T hidden paths."""
    T, K = len(y), model.n_states
    A = model.A if model.A.ndim == 3 else np.repeat(model.A[None], max(T - 1, 0), axis=0)
    out = {}
    for path in itertools.product(range(K), repeat=T):
        p = model.pi[path[0]] * model.B[path[0], y[0]]
        for s in range(1, T):
            p *= A[s - 1, path[s - 1], path[s]] * model.B[path[s], y[s]]
        out[path] = p
    return out


def brute_suffix(model: HMM, y):
    """P(y_{t+1:T} | S_t = i) by enumerating suffix paths."""
    T, K = len(y), model.n_states
    A = model.A if model.A.ndim == 3 else np.repeat(model.A[None], max(T - 1, 0), axis=0)
    out = np.ones((T, K))
    for t in range(T - 1):
        for i in range(K):
            total = 0.0
            for suffix in itertools.product(range(K), repeat=T - 1 - t):
                p, prev = 1.0, i
                for k, s in enumerate(suffix):
                    p *= A[t + k, prev, s] * model.B[s, y[t + 1 + k]]
                    prev = s
                total += p
            out[t, i] = total
    return out


def brute_marginals(model: HMM, y):
    probs = path_probs(model, y)
    T, K = len(y), model.n_states
    m = np.zeros((T, K))
    for path, p in probs.items():
        for t, s in enumerate(path):
            m[t, s] += p
    total = sum(probs.values())
    return m / total, total


def brute_viterbi(model: HMM, y):
    probs = path_probs(model, y)
    best = max(probs.values())
    # Mathematically tied paths (same factors in a different order) can differ by one
    # ulp in floating point, so any path within 1e-9 relative of the optimum counts.
    winners = sorted(p for p, v in probs.items() if v >= best * (1 - 1e-9))
    return best, winners


def random_model(rng, K=2, M=2, time_varying_T=None):
    pi = rng.dirichlet(np.ones(K))
    B = rng.dirichlet(np.ones(M), size=K)
    if time_varying_T is None:
        A = rng.dirichlet(np.ones(K), size=K)
    else:
        A = rng.dirichlet(np.ones(K), size=(time_varying_T - 1, K))
    return HMM(pi=pi, A=A, B=B)


def assert_log_matches(log_values, probs):
    zero = probs == 0
    assert np.all(np.isneginf(log_values[zero]))
    np.testing.assert_allclose(log_values[~zero], np.log(probs[~zero]), rtol=1e-10, atol=1e-12)


CASES = (
    [("hom", T, 2, 2) for T in range(1, 9)]
    + [("tv", T, 2, 2) for T in (2, 4, 7)]
    + [("hom", 5, 3, 3), ("tv", 5, 3, 2)]
)


@pytest.mark.parametrize("kind,T,K,M", CASES)
def test_all_algorithms_match_enumeration(kind, T, K, M):
    # Deterministic seed (built-in hash() of strings is randomized per process).
    rng = np.random.default_rng([kind == "tv", T, K, M])
    for _ in range(4):
        model = random_model(rng, K, M, time_varying_T=T if kind == "tv" and T > 1 else None)
        y = rng.integers(0, M, size=T)

        bwd = backward(model, y)
        assert_log_matches(bwd.log_beta, brute_suffix(model, y))

        marg, total = brute_marginals(model, y)
        fwd = forward(model, y)
        assert bwd.loglik == pytest.approx(np.log(total), rel=1e-10)
        assert fwd.loglik == pytest.approx(bwd.loglik, rel=1e-10)
        sm = smoothing(fwd, bwd)
        assert sm.defined
        np.testing.assert_allclose(sm.smoothed, marg, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(sm.log_norm, fwd.loglik, rtol=1e-10)

        vit = viterbi(model, y)
        best, winners = brute_viterbi(model, y)
        assert vit.best_score == pytest.approx(np.log(best), rel=1e-10)
        assert tuple(vit.path) in winners
        # the decoded path's own probability equals the optimum
        assert path_probs(model, y)[tuple(vit.path)] == pytest.approx(best, rel=1e-10)


def test_preset_filtering_vs_smoothing_known_values():
    res = infer_all(PRESET_MODEL, PRESET_OBS)
    # Filtering at t=1 uses only y1=0: 0.5*0.8 / (0.5*0.8 + 0.5*0.2) = 0.8
    assert res["forward"].filtered[0, 0] == pytest.approx(0.8)
    marg, _ = brute_marginals(PRESET_MODEL, list(PRESET_OBS))
    np.testing.assert_allclose(res["smoothing"].smoothed, marg)
    # Later ones pull the smoothed state-0 probability at t=1 below its filtered value.
    assert res["smoothing"].smoothed[0, 0] < 0.8


def test_backward_terms_reconstruct_step():
    bwd = backward(PRESET_MODEL, PRESET_OBS)
    log_A, B = np.log(PRESET_MODEL.A), PRESET_MODEL.B
    t = 1
    for i in range(2):
        terms = [log_A[i, j] + np.log(B[j, PRESET_OBS[t + 1]]) + bwd.log_beta[t + 1, j] for j in range(2)]
        np.testing.assert_allclose(bwd.terms[t, i], terms)
        assert bwd.log_beta[t, i] == pytest.approx(np.logaddexp(*terms))
    assert np.all(bwd.log_beta[-1] == 0.0)
    assert np.all(np.isneginf(bwd.terms[-1]))


def test_viterbi_ties_choose_lowest_index():
    # Fully symmetric model: every path has the same probability.
    model = two_state_binary(0.5, (0.5, 0.5), (0.5, 0.5))
    vit = viterbi(model, [0, 1, 0, 1])
    np.testing.assert_array_equal(vit.path, [0, 0, 0, 0])
    np.testing.assert_array_equal(vit.pointers[1:], 0)
    assert vit.pointers[0].tolist() == [NO_POINTER, NO_POINTER]


def test_t1():
    res = infer_all(PRESET_MODEL, [1])
    assert res["backward"].log_beta.tolist() == [[0.0, 0.0]]
    np.testing.assert_allclose(res["smoothing"].smoothed, res["forward"].filtered)
    assert res["viterbi"].path.tolist() == [1]
    assert res["viterbi"].best_score == pytest.approx(np.log(0.4))


def test_impossible_sequence_has_undefined_smoothing_and_no_path():
    model = two_state_binary(0.0, (0.0, 1.0), (0.0, 1.0))  # stuck in state 0 emitting 0
    y = [0, 0, 1, 0]
    with np.errstate(all="raise"):
        res = infer_all(model, y)
    assert np.isneginf(res["backward"].loglik)
    assert not res["smoothing"].defined
    np.testing.assert_array_equal(res["smoothing"].smoothed, 0.0)
    assert res["viterbi"].path is None
    assert np.isneginf(res["viterbi"].best_score)
    for arr in (res["backward"].log_beta, res["viterbi"].log_delta, res["smoothing"].log_joint):
        assert not np.any(np.isnan(arr))


def test_unreachable_nodes_have_no_pointer():
    model = two_state_binary(0.0, (0.0, 1.0), (0.3, 0.7))  # state 1 is never entered
    vit = viterbi(model, [0, 1, 1])
    assert np.all(np.isneginf(vit.log_delta[:, 1]))
    assert np.all(vit.pointers[1:, 1] == NO_POINTER)
    assert np.all(vit.pointers[1:, 0] == 0)
    assert vit.path.tolist() == [0, 0, 0]


def test_deterministic_model_matches_enumeration():
    model = two_state_binary(1.0, (1.0, 1.0), (0.0, 1.0))  # alternates 1,0,1,... and emits its state
    y = [1, 0, 1, 0]
    res = infer_all(model, y)
    assert res["forward"].loglik == 0.0
    np.testing.assert_array_equal(res["viterbi"].path, [1, 0, 1, 0])
    np.testing.assert_allclose(res["smoothing"].smoothed, brute_marginals(model, y)[0])


def test_fast_core_matches_traced_versions():
    rng = np.random.default_rng(3)
    T = 40
    model = random_model(rng, 3, 4, time_varying_T=T)
    y = rng.integers(0, 4, size=T)
    log_A = np.log(model.A)
    log_emit = np.log(model.B[:, y].T)
    ll, la, lb = log_forward_backward(np.log(model.pi), log_A, log_emit)
    fwd, bwd = forward(model, y), backward(model, y)
    np.testing.assert_allclose(la, fwd.log_alpha)
    np.testing.assert_allclose(lb, bwd.log_beta)
    assert ll == pytest.approx(fwd.loglik)
    assert log_forward_loglik(np.log(model.pi), log_A, log_emit) == pytest.approx(ll)
    gamma, xi = posteriors(la, lb, log_A, log_emit, ll)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0)
    np.testing.assert_allclose(xi.sum(axis=(1, 2)), 1.0)
    np.testing.assert_allclose(xi.sum(axis=2), gamma[:-1])
    np.testing.assert_allclose(xi.sum(axis=1), gamma[1:])


def test_pairwise_posteriors_match_enumeration():
    rng = np.random.default_rng(9)
    T = 5
    model = random_model(rng, time_varying_T=T)
    y = rng.integers(0, 2, size=T)
    probs = path_probs(model, y)
    total = sum(probs.values())
    xi_brute = np.zeros((T - 1, 2, 2))
    for path, p in probs.items():
        for t in range(T - 1):
            xi_brute[t, path[t], path[t + 1]] += p / total
    log_A, log_emit = np.log(model.A), np.log(model.B[:, y].T)
    ll, la, lb = log_forward_backward(np.log(model.pi), log_A, log_emit)
    _, xi = posteriors(la, lb, log_A, log_emit, ll)
    np.testing.assert_allclose(xi, xi_brute, rtol=1e-9)


def test_long_sequence_smoothing_stable():
    from hmmlab import simulate

    model = two_state_binary(0.3, (0.05, 0.2), (0.1, 0.9))
    _, y = simulate(model, 3000, seed=2)
    res = infer_all(model, y)
    assert np.isfinite(res["backward"].loglik)
    assert res["backward"].loglik == pytest.approx(res["forward"].loglik, rel=1e-10)
    np.testing.assert_allclose(res["smoothing"].smoothed.sum(axis=1), 1.0)
    assert res["viterbi"].path is not None


def test_lse_matches_scipy_including_neg_inf():
    from scipy.special import logsumexp

    from hmmlab.forward import lse

    rng = np.random.default_rng(0)
    for _ in range(50):
        a = rng.normal(scale=300, size=(3, 4))
        a[rng.random(a.shape) < 0.3] = -np.inf
        for axis in (None, 0, 1):
            # Underflow of terms far below the maximum is expected and harmless in LSE;
            # divide-by-zero, invalid (NaN) or overflow would indicate a bug.
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                got = lse(a, axis=axis)
            np.testing.assert_allclose(got, logsumexp(a, axis=axis), rtol=1e-12)
    with np.errstate(all="raise"):
        assert lse(np.full(3, -np.inf)) == -np.inf
        np.testing.assert_array_equal(lse(np.full((2, 2), -np.inf), axis=0), [-np.inf, -np.inf])


@pytest.mark.parametrize("T,K,seed", [(1, 2, 0), (2, 2, 1), (3, 3, 2), (17, 2, 3), (64, 3, 4), (1000, 2, 5)])
def test_scan_forward_backward_equals_sequential_loop(T, K, seed):
    from hmmlab.inference import log_forward_backward_loop

    rng = np.random.default_rng(seed)
    model = random_model(rng, K, 3, time_varying_T=T if T > 1 else None)
    y = rng.integers(0, 3, size=T)
    log_A = np.log(model.transitions(T))
    log_emit = np.log(model.B[:, y].T)
    a = log_forward_backward(np.log(model.pi), log_A, log_emit)
    b = log_forward_backward_loop(np.log(model.pi), log_A, log_emit)
    assert a[0] == pytest.approx(b[0], rel=1e-12)
    np.testing.assert_allclose(a[1], b[1], rtol=1e-11)
    np.testing.assert_allclose(a[2], b[2], rtol=1e-11, atol=1e-11)


def test_scan_handles_zeros_and_impossible_sequences():
    from hmmlab.inference import log_forward_backward_loop

    model = two_state_binary(0.0, (0.0, 1.0), (0.0, 1.0))
    for y in ([0, 0, 0, 0], [0, 0, 1, 0]):
        y = np.array(y)
        with np.errstate(divide="ignore"):
            args = (np.log(model.pi), np.log(model.transitions(4)), np.log(model.B[:, y].T))
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            a = log_forward_backward(*args)
        b = log_forward_backward_loop(*args)
        assert a[0] == b[0]
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])

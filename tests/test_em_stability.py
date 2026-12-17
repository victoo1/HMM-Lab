"""Baum-Welch EM and the naive-vs-log stability comparison."""

import itertools

import numpy as np
import pytest

from hmmlab import HMM, simulate, two_state_binary
from hmmlab.em import align_states, alignment_cost, apply_alignment, fit_em, relabel_path
from hmmlab.stability import compare, lse_example, naive_forward_prefix


def brute_expected_counts(pi, A, B, y):
    """Expected initial, transition and emission counts by enumerating all paths."""
    K, M, T = len(pi), B.shape[1], len(y)
    c_pi, c_A, c_B = np.zeros(K), np.zeros((K, K)), np.zeros((K, M))
    total = 0.0
    for path in itertools.product(range(K), repeat=T):
        p = pi[path[0]] * B[path[0], y[0]]
        for t in range(1, T):
            p *= A[path[t - 1], path[t]] * B[path[t], y[t]]
        total += p
        c_pi[path[0]] += p
        for t in range(T):
            c_B[path[t], y[t]] += p
        for t in range(T - 1):
            c_A[path[t], path[t + 1]] += p
    return c_pi / total, c_A / total, c_B / total


@pytest.mark.parametrize("K,M,T", [(2, 2, 6), (3, 2, 5), (2, 3, 6)])
def test_one_m_step_equals_enumerated_expected_counts(K, M, T):
    rng = np.random.default_rng(K * 100 + M * 10 + T)
    pi = rng.dirichlet(np.ones(K))
    A = rng.dirichlet(np.ones(K), size=K)
    B = rng.dirichlet(np.ones(M), size=K)
    y = rng.integers(0, M, size=T)
    y[:M] = np.arange(M)  # every symbol appears
    res = fit_em(y, K=K, M=M, n_starts=1, max_iter=1, tol=1e-300, inits=[(pi, A, B)])
    upd = res.starts[0].params[1]
    c_pi, c_A, c_B = brute_expected_counts(pi, A, B, y)
    np.testing.assert_allclose(upd["pi"], c_pi, rtol=1e-10)
    np.testing.assert_allclose(upd["A"], c_A / c_A.sum(axis=1, keepdims=True), rtol=1e-10)
    np.testing.assert_allclose(upd["B"], c_B / c_B.sum(axis=1, keepdims=True), rtol=1e-10)


@pytest.mark.parametrize("seed", range(5))
def test_em_monotone_and_stochastic(seed):
    truth = two_state_binary(0.4, (0.1, 0.2), (0.15, 0.85))
    _, y = simulate(truth, 300, seed=seed)
    res = fit_em(y, K=2, n_starts=3, max_iter=300, tol=1e-8, seed=seed)
    assert res.best is not None
    for s in res.starts:
        assert s.status in ("converged", "max_iter")
        assert np.all(np.diff(s.loglik) >= -1e-8)
        assert s.decreases == []
        for p in s.params:
            for key in ("pi", "A", "B"):
                arr = np.asarray(p[key])
                assert np.all(arr >= 0)
                np.testing.assert_allclose(arr.sum(axis=-1), 1.0, atol=1e-12)
    assert res.best.final_loglik == max(s.final_loglik for s in res.starts)


def test_em_recovers_well_separated_model_with_alignment():
    truth = HMM(pi=[0.5, 0.5], A=[[0.95, 0.05], [0.1, 0.9]], B=[[0.9, 0.1], [0.2, 0.8]])
    _, y = simulate(truth, 4000, seed=3)
    res = fit_em(y, K=2, max_iter=500, tol=1e-9, seed=1)
    est = res.best.final
    perm = align_states(est["A"], est["B"], truth.A, truth.B)
    al = apply_alignment(est, perm)
    np.testing.assert_allclose(al["A"], truth.A, atol=0.05)
    np.testing.assert_allclose(al["B"], truth.B, atol=0.05)


def test_alignment_recovers_known_permutation():
    rng = np.random.default_rng(2)
    K = 3
    A = rng.dirichlet(np.ones(K), size=K)
    B = rng.dirichlet(np.ones(4), size=K)
    perm = np.array([2, 0, 1])
    inv = np.argsort(perm)
    A_est, B_est = A[np.ix_(inv, inv)], B[inv]  # est state l is true state perm-inverse
    got = align_states(A_est, B_est, A, B)
    assert alignment_cost(A_est, B_est, A, B, got) == pytest.approx(0.0, abs=1e-24)
    al = apply_alignment({"pi": np.ones(K) / K, "A": A_est, "B": B_est}, got)
    np.testing.assert_allclose(al["A"], A)
    np.testing.assert_allclose(al["B"], B)
    path_est = np.array([0, 1, 2, 2])
    relab = relabel_path(path_est, got)
    np.testing.assert_array_equal(np.asarray(got)[relab], path_est)


def test_zero_expected_counts_keep_previous_rows():
    # State 2 only emits symbol 2, which never appears: its posterior mass is exactly 0.
    pi = np.array([0.5, 0.5, 0.0])
    A = np.array([[0.8, 0.2, 0.0], [0.3, 0.7, 0.0], [0.2, 0.3, 0.5]])
    B = np.array([[0.7, 0.3, 0.0], [0.2, 0.8, 0.0], [0.0, 0.0, 1.0]])
    y = [0, 1, 1, 0, 1]
    res = fit_em(y, K=3, M=3, n_starts=1, max_iter=3, tol=1e-300, inits=[(pi, A, B)])
    s = res.starts[0]
    for p in s.params:
        np.testing.assert_array_equal(p["A"][2], A[2])
        np.testing.assert_array_equal(p["B"][2], B[2])
    assert (1, "A", 2) in s.retained_rows and (1, "B", 2) in s.retained_rows


def test_fixed_initial_distribution_is_not_updated():
    _, y = simulate(two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8)), 50, seed=0)
    res = fit_em(y, K=2, learn_pi=False, pi_fixed=[0.3, 0.7], max_iter=20)
    for s in res.starts:
        for p in s.params:
            assert p["pi"] == [0.3, 0.7]


def test_impossible_sequence_fails_explicitly():
    # Explicit init where symbol 1 has zero emission probability in every state.
    init = (np.array([0.5, 0.5]), np.full((2, 2), 0.5), np.array([[1.0, 0.0], [1.0, 0.0]]))
    res = fit_em([0, 1, 0], K=2, M=2, n_starts=1, inits=[init])
    assert res.status == "failed" and res.best is None
    assert res.starts[0].status == "failed"
    assert "zero likelihood" in res.starts[0].message


def test_t1_and_max_iter_status():
    res = fit_em([1], K=2, M=2, max_iter=5)
    assert res.best is not None  # T=1: transitions have no expected counts and are retained
    _, y = simulate(two_state_binary(0.5, (0.3, 0.3), (0.4, 0.6)), 200, seed=1)
    res = fit_em(y, K=2, max_iter=2, tol=1e-12)
    assert all(s.status == "max_iter" and len(s.loglik) == 3 for s in res.starts)


def test_em_seeded_starts_are_reproducible():
    _, y = simulate(two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8)), 80, seed=4)
    a = fit_em(y, seed=9)
    b = fit_em(y, seed=9)
    assert [s.loglik for s in a.starts] == [s.loglik for s in b.starts]


@pytest.mark.parametrize("bad", [[], [0, -1], [0, 1.5], [[0, 1]]])
def test_em_rejects_invalid(bad):
    with pytest.raises(ValueError):
        fit_em(np.array(bad), K=2, M=2)


# ----------------------------------------------------------------- stability

def test_naive_and_stable_agree_on_short_sequences():
    model = two_state_binary(0.3, (0.05, 0.2), (0.1, 0.9))
    _, y = simulate(model, 50, seed=1)
    r = compare(model, y)
    assert r.first_underflow is None and r.first_impossible is None
    assert r.agree_until == 50
    np.testing.assert_allclose(np.log(r.naive_prefix), r.log_prefix, rtol=1e-10)


def test_long_sequence_underflows_naively_but_not_in_log_space():
    model = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
    _, y = simulate(model, 5000, seed=615)
    r = compare(model, y)
    assert r.first_underflow is not None
    assert r.first_impossible is None
    assert np.all(np.isfinite(r.log_prefix))
    t = r.first_underflow
    assert r.naive_prefix[t] == 0.0 and r.naive_prefix[t - 1] > 0.0
    assert r.first_subnormal is not None and r.first_subnormal < t
    # before subnormal territory the two agree
    k = r.first_subnormal
    np.testing.assert_allclose(np.log(r.naive_prefix[:k]), r.log_prefix[:k], rtol=1e-9)
    # underflow time is where the true log likelihood drops below log(min subnormal) ~ -744.4
    assert r.log_prefix[t] < np.log(np.nextafter(0, 1)) + 1


def test_mathematical_zero_is_distinguished_from_underflow():
    model = two_state_binary(0.0, (0.0, 1.0), (0.0, 1.0))  # stuck in state 0 emitting 0
    r = compare(model, [0, 0, 1, 0])
    assert r.first_impossible == 2
    assert r.first_underflow is None
    assert r.naive_prefix[2] == 0.0 and np.isneginf(r.log_prefix[2])


def test_naive_prefix_matches_definition():
    model = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
    y = [0, 1, 1]
    expected = [0.5 * 0.8 + 0.5 * 0.2]
    assert naive_forward_prefix(model, y)[0] == pytest.approx(expected[0])


def test_lse_example():
    ex = lse_example([-1000.0, -1001.0])
    assert ex["naive_sum"] == 0.0 and ex["naive_result"] == -np.inf
    assert ex["stable_result"] == pytest.approx(-1000 + np.log1p(np.exp(-1.0)))

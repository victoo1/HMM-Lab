"""Covariate-dependent HMM: transitions, likelihood, gradient and optimizer reporting."""

import inspect

import numpy as np
import pytest

from hmmlab import forward, forward_loglik, two_state_binary
from hmmlab.covariate import (
    BOUNDS,
    DEFAULT_TRUTH,
    Objective,
    covariate_model,
    fit_covariate,
    likelihood_slice,
    log_sigmoid,
    simulate_covariate,
    transition_logs,
)


def test_log_sigmoid_stable_extremes():
    with np.errstate(divide="raise", invalid="raise", over="raise"):  # underflow is benign
        v = log_sigmoid(np.array([-800.0, 0.0, 800.0]))
    np.testing.assert_allclose(v, [-800.0, np.log(0.5), 0.0])
    assert np.exp(log_sigmoid(3.0)) == pytest.approx(1 / (1 + np.exp(-3.0)))


def test_transition_rows_are_stochastic_and_match_definition():
    x = np.array([-2.0, 0.0, 1.5])
    th = np.array([-1.0, 0.8, -0.8, -0.6])
    A = np.exp(transition_logs(th, x))
    np.testing.assert_allclose(A.sum(axis=2), 1.0)
    q01 = 1 / (1 + np.exp(-(th[0] + th[1] * x)))
    q10 = 1 / (1 + np.exp(-(th[2] + th[3] * x)))
    np.testing.assert_allclose(A[:, 0, 1], q01)
    np.testing.assert_allclose(A[:, 1, 0], q10)


def test_zero_slope_equals_homogeneous_inference():
    x, _, y = simulate_covariate(60, 4)
    a01, a10 = -1.2, 0.4
    q01, q10 = 1 / (1 + np.exp(-a01)), 1 / (1 + np.exp(-a10))
    hom = two_state_binary(0.5, (q01, q10), (0.15, 0.85))
    tv = covariate_model([a01, 0.0, a10, 0.0], x, separation="high")
    np.testing.assert_allclose(forward(tv, y).log_alpha, forward(hom, y).log_alpha, rtol=1e-12)
    assert -Objective(x, y).nll([a01, 0.0, a10, 0.0]) == pytest.approx(forward_loglik(hom, y), rel=1e-12)


def test_objective_matches_forward_on_time_varying_model():
    x, _, y = simulate_covariate(40, 5, separation="low")
    th = np.array([0.3, -1.1, -0.2, 0.7])
    model = covariate_model(th, x, separation="low")
    assert -Objective(x, y, separation="low").nll(th) == pytest.approx(forward_loglik(model, y), rel=1e-10)


def test_last_covariate_is_ignored():
    x, _, y = simulate_covariate(30, 6)
    x2 = x.copy()
    x2[-1] = 99.0
    th = DEFAULT_TRUTH
    assert Objective(x, y).nll(th) == Objective(x2, y).nll(th)


@pytest.mark.parametrize("sep", ["low", "high"])
def test_gradient_matches_finite_differences(sep):
    x, _, y = simulate_covariate(200, 7, separation=sep)
    obj = Objective(x, y, separation=sep)
    for th in (np.zeros(4), DEFAULT_TRUTH, np.array([2.0, -3.0, 1.0, 4.0])):
        _, g = obj.value_and_grad(th)
        h = 1e-6
        fd = np.array([(obj.nll(th + h * e) - obj.nll(th - h * e)) / (2 * h) for e in np.eye(4)])
        np.testing.assert_allclose(g, fd, rtol=1e-5, atol=1e-5)


def test_fit_recovers_truth_on_long_high_separation_sequence():
    x, _, y = simulate_covariate(4000, 11, separation="high")
    fit = fit_covariate(x, y, separation="high")
    assert fit.status == "converged"
    assert not fit.boundary
    np.testing.assert_allclose(fit.theta, DEFAULT_TRUTH, atol=0.35)
    # best solution is the minimum over converged starts and each start records real iterates
    assert fit.loglik == pytest.approx(-min(s.nll for s in fit.starts if s.converged))
    for s in fit.starts:
        assert len(s.iterates) == s.n_iter + 1 == len(s.objective)
        assert s.objective[-1] == pytest.approx(s.nll)
        assert np.all(np.diff(s.objective) <= 1e-9)  # L-BFGS-B accepted steps never increase f


def test_fitter_signature_has_no_truth_or_states():
    params = set(inspect.signature(fit_covariate).parameters)
    assert not params & {"states", "truth", "s", "theta_true"}


def test_constant_covariate_rejected():
    y = np.array([0, 1, 1, 0, 1])
    with pytest.raises(ValueError, match="identifiable"):
        fit_covariate(np.ones(5), y)
    # varying only in the unused last entry is still constant on x_1..x_{T-1}
    with pytest.raises(ValueError, match="identifiable"):
        fit_covariate(np.array([1, 1, 1, 1, 5.0]), y)


@pytest.mark.parametrize(
    "x,y,msg",
    [
        ([0.5], [1], "T >= 2"),
        ([0.1, np.nan, 0.3], [0, 1, 0], "finite"),
        ([0.1, 0.2, 0.3], [0, 2, 1], "0 or 1"),
        ([0.1, 0.2], [0, 1], "identifiable"),  # T=2: one outgoing covariate cannot separate alpha, beta
        ([0.1, 0.2, 0.3], [0, 1], "equal length"),
    ],
)
def test_invalid_inputs(x, y, msg):
    with pytest.raises(ValueError, match=msg):
        fit_covariate(np.array(x), np.array(y))


def test_boundary_hits_are_flagged():
    # Observations that switch exactly when x is positive push the slope toward +inf.
    rng = np.random.default_rng(0)
    T = 60
    x = rng.standard_normal(T)
    s = np.zeros(T, dtype=int)
    for t in range(1, T):
        s[t] = 1 - s[t - 1] if x[t - 1] > 0 else s[t - 1]
    B = np.array([[1 - 1e-6, 1e-6], [1e-6, 1 - 1e-6]])
    fit = fit_covariate(x, s, B=B)
    assert fit.status == "converged"
    assert fit.boundary
    assert fit.boundary_params
    for name in fit.boundary_params:
        k = ["alpha01", "beta01", "alpha10", "beta10"].index(name)
        assert abs(abs(fit.theta[k]) - BOUNDS[1]) <= 1e-4


def test_failed_fit_reported_when_no_start_is_finite():
    # Deterministic emissions with an observation sequence that is impossible for any theta:
    # state 0 always emits 0, state 1 always emits 1, pi forces state 0, but y_1 = 1.
    x = np.array([0.1, -0.5, 0.7])
    y = np.array([1, 0, 1])
    B = np.array([[1.0, 0.0], [0.0, 1.0]])
    fit = fit_covariate(x, y, pi=np.array([1.0, 0.0]), B=B)
    assert fit.status == "failed"
    assert fit.theta is None
    assert all(not s.converged for s in fit.starts)


def test_slice_shape_and_center():
    x, _, y = simulate_covariate(500, 3)  # interior optimum (T=100 with this seed hits a bound)
    fit = fit_covariate(x, y)
    assert not fit.boundary
    gi, gj, ll = likelihood_slice(x, y, fit.theta, pair=(0, 1), n=7, span=1.0)
    assert ll.shape == (7, 7)
    assert ll[3, 3] == pytest.approx(fit.loglik, rel=1e-9)  # grid centre is the fitted point
    assert np.all(ll <= fit.loglik + 1e-6)  # fitted optimum is a maximum of the slice


def test_simulation_is_reproducible():
    a = simulate_covariate(50, 615)
    b = simulate_covariate(50, 615)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_slice_grid_is_clipped_to_bounds():
    x, _, y = simulate_covariate(100, 3)
    theta = [7.5, 0.0, -7.9, 0.0]
    gi, gj, ll = likelihood_slice(x, y, theta, pair=(0, 2), n=5, span=2.0)
    assert gi.max() == BOUNDS[1] and gj.min() == BOUNDS[0]
    assert np.all(np.isfinite(ll))


# ---- extreme covariates: log-space transitions must survive inference (review finding 2)

EXTREME = dict(theta=[0.0, -1.0, 0.0, 0.0], x=[1000.0, 0.0], pi=np.array([1.0, 0.0]),
               B=np.array([[1.0, 0.0], [0.0, 1.0]]), y=[0, 1])


def test_extreme_covariate_sequence_stays_possible():
    """q01 = logistic(-1000): log q01 = -1000 is finite, but exp(-1000) == 0.0 in float64.

    The only path is 0 -> 1, so log L = log q01 = log_sigmoid(-1000) (= -1000 to double precision).
    """
    from hmmlab.inference import infer_all
    from hmmlab.forward import forward_loglik as fwd_ll

    e = EXTREME
    expected = float(log_sigmoid(-1000.0))
    assert expected == pytest.approx(-1000.0, abs=1e-12)
    assert np.exp(expected) == 0.0  # the round trip through probabilities would lose it

    model = covariate_model(e["theta"], e["x"], pi=e["pi"], B=e["B"])
    assert model.log_A is not None and model.log_A[0, 0, 1] == expected
    res = infer_all(model, e["y"])
    assert res["forward"].loglik == pytest.approx(expected, abs=1e-9)
    assert fwd_ll(model, e["y"]) == pytest.approx(expected, abs=1e-9)
    assert res["backward"].loglik == pytest.approx(expected, abs=1e-9)
    assert res["viterbi"].best_score == pytest.approx(expected, abs=1e-9)
    assert res["viterbi"].path.tolist() == [0, 1]
    assert res["smoothing"].defined
    np.testing.assert_allclose(res["smoothing"].smoothed, [[1, 0], [0, 1]], atol=1e-12)
    # The optimizer's log-space likelihood agrees. (Objective itself rejects T=2 because
    # x_1..x_{T-1} is a single, constant value; it uses this same primitive.)
    from hmmlab.forward import safe_log
    from hmmlab.inference import log_forward_loglik
    ll = log_forward_loglik(safe_log(e["pi"]), transition_logs(e["theta"], np.array(e["x"][:-1])),
                            safe_log(e["B"][:, e["y"]].T))
    assert ll == pytest.approx(expected, abs=1e-9)


def test_log_A_no_epsilon_clipping():
    """A true structural zero stays -inf; a tiny probability stays finite (no clipping either way)."""
    lo = transition_logs([0.0, -1.0, 0.0, 0.0], np.array([1000.0, 800.0]))
    assert np.all(np.isfinite(lo))
    np.testing.assert_allclose(lo[:, 0, 1], [-1000.0, -800.0], atol=1e-12)
    m = two_state_binary(0.5, (0.0, 0.1), (0.2, 0.8))
    assert m.log_transitions(3)[0, 0, 1] == -np.inf


def test_hmm_log_A_validation():
    from hmmlab import HMM

    A = np.array([[0.9, 0.1], [0.2, 0.8]])
    ok = HMM(pi=[0.5, 0.5], A=A, B=np.eye(2), log_A=np.log(A))
    np.testing.assert_allclose(ok.log_transitions(3)[1], np.log(A))
    for bad in (np.log(A)[:1], np.log(A) + 0.1, np.log(A[::-1])):
        with pytest.raises(ValueError):
            HMM(pi=[0.5, 0.5], A=A, B=np.eye(2), log_A=bad)


def test_inference_api_extreme_covariate():
    from fastapi.testclient import TestClient

    from backend.main import app

    r = TestClient(app).post("/api/inference", json={
        "params": {"p_init1": 0.0, "switch01": 0.1, "switch10": 0.1, "emit1_s0": 0.0, "emit1_s1": 1.0},
        "obs": [0, 1], "covariate": {"x": [1000.0, 0.0], "theta": [0.0, -1.0, 0.0, 0.0]},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["possible"] is True
    assert body["loglik"] == pytest.approx(-1000.0, abs=1e-9)
    assert body["log_A"][0][0][1] == pytest.approx(-1000.0, abs=1e-9)
    assert body["viterbi"]["path"] == [0, 1]

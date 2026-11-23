"""Headless tests of the Streamlit app using streamlit.testing.AppTest."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hmmlab import forward, simulate, two_state_binary

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def fresh_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def simulate_now(at: AppTest) -> AppTest:
    at.button(key="simulate").click().run()
    assert not at.exception
    return at


def test_app_starts_without_data():
    at = fresh_app()
    assert "committed" not in at.session_state


def test_simulate_commits_params_and_matches_core_api():
    at = simulate_now(fresh_app())
    run = at.session_state["committed"]
    assert run["params"]["T"] == 12 and run["params"]["seed"] == 615

    model = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
    states, obs = simulate(model, 12, 615)
    np.testing.assert_array_equal(run["states"], states)
    np.testing.assert_array_equal(run["obs"], obs)
    assert run["trace"].loglik == pytest.approx(forward(model, obs).loglik)


def test_sequence_persists_across_display_interactions():
    at = simulate_now(fresh_app())
    obs_before = at.session_state["committed"]["obs"].copy()
    at.checkbox(key="reveal_states").check().run()
    at.checkbox(key="reveal_states").uncheck().run()
    np.testing.assert_array_equal(at.session_state["committed"]["obs"], obs_before)


def test_edited_params_apply_only_on_simulate():
    at = simulate_now(fresh_app())
    params_before = dict(at.session_state["committed"]["params"])
    obs_before = at.session_state["committed"]["obs"].copy()
    at.number_input(key="w_seed").set_value(1).run()
    at.number_input(key="w_T").set_value(20).run()

    # Edits are pending: committed record unchanged, a notice is shown.
    assert at.session_state["committed"]["params"] == params_before
    np.testing.assert_array_equal(at.session_state["committed"]["obs"], obs_before)
    assert any("Click **Simulate**" in el.value for el in at.info)

    simulate_now(at)
    run = at.session_state["committed"]
    assert run["params"]["seed"] == 1 and len(run["obs"]) == 20
    assert not at.info  # pending notice gone


def test_deterministic_model_runs_without_error():
    at = fresh_app()
    # Starts in state 0, never leaves, and state 0 always emits 0: log likelihood is exactly 0.
    # (Simulated data is always possible under its own model, so -inf cannot arise here.)
    at.number_input(key="w_p_init1").set_value(0.0)
    at.number_input(key="w_switch01").set_value(0.0)
    at.number_input(key="w_emit1_s0").set_value(0.0)
    at.run()
    simulate_now(at)
    run = at.session_state["committed"]
    np.testing.assert_array_equal(run["states"], 0)
    np.testing.assert_array_equal(run["obs"], 0)
    assert run["trace"].loglik == 0.0

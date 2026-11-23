"""HMM Lab: minimal Streamlit app (simulate + Forward).

Run with:  streamlit run app.py

State model: the sidebar widgets hold *pending* parameters. Clicking Simulate
commits the parameters together with the simulated data and Forward trace in
st.session_state["committed"]. Everything displayed comes from that committed
record, so editing widgets or toggling display options never changes it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from hmmlab import forward, simulate, two_state_binary

DEFAULTS = {
    "p_init1": 0.5,
    "switch01": 0.1,
    "switch10": 0.1,
    "emit1_s0": 0.2,
    "emit1_s1": 0.8,
    "T": 12,
    "seed": 615,
}
T_MIN, T_MAX = 1, 30


def run_simulation(params: dict) -> dict:
    """Build the model, simulate, run Forward; return one committed record."""
    model = two_state_binary(
        params["p_init1"],
        (params["switch01"], params["switch10"]),
        (params["emit1_s0"], params["emit1_s1"]),
    )
    states, obs = simulate(model, params["T"], params["seed"])
    trace = forward(model, obs)
    return {"params": dict(params), "states": states, "obs": obs, "trace": trace}


def fmt_log(x: float) -> str:
    return "−∞" if math.isinf(x) and x < 0 else f"{x:.4f}"


def sidebar_params() -> dict:
    st.sidebar.header("Model parameters")
    prob = dict(min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
    p = {
        "p_init1": st.sidebar.number_input("Initial P(S₁ = 1)", value=DEFAULTS["p_init1"], key="w_p_init1", **prob),
        "switch01": st.sidebar.number_input("P(switch | state 0)", value=DEFAULTS["switch01"], key="w_switch01", **prob),
        "switch10": st.sidebar.number_input("P(switch | state 1)", value=DEFAULTS["switch10"], key="w_switch10", **prob),
        "emit1_s0": st.sidebar.number_input("P(Y = 1 | S = 0)", value=DEFAULTS["emit1_s0"], key="w_emit1_s0", **prob),
        "emit1_s1": st.sidebar.number_input("P(Y = 1 | S = 1)", value=DEFAULTS["emit1_s1"], key="w_emit1_s1", **prob),
    }
    st.sidebar.header("Simulation")
    p["T"] = int(st.sidebar.number_input("Sequence length T", min_value=T_MIN, max_value=T_MAX, value=DEFAULTS["T"], step=1, key="w_T"))
    p["seed"] = int(st.sidebar.number_input("Random seed", min_value=0, value=DEFAULTS["seed"], step=1, key="w_seed"))
    return p


def show_committed(run: dict, pending: dict) -> None:
    params, states, obs, trace = run["params"], run["states"], run["obs"], run["trace"]
    T = len(obs)
    times = np.arange(1, T + 1)

    if pending != params:
        st.info("Parameters edited. Click **Simulate** to apply them; results below use the last simulated model.")

    st.subheader("Model used for this sequence")
    st.markdown(
        f"π = ({1 - params['p_init1']:.2f}, {params['p_init1']:.2f}) · "
        f"P(switch | 0) = {params['switch01']:.2f}, P(switch | 1) = {params['switch10']:.2f} · "
        f"P(Y=1 | S=0) = {params['emit1_s0']:.2f}, P(Y=1 | S=1) = {params['emit1_s1']:.2f} · "
        f"T = {params['T']}, seed = {params['seed']}"
    )

    st.subheader("Sequence")
    reveal = st.checkbox("Reveal true hidden states", value=False, key="reveal_states")
    seq = {"Observation yₜ": obs}
    if reveal:
        seq["Hidden state Sₜ"] = states
    st.dataframe(pd.DataFrame(seq, index=pd.Index(times, name="t")).T, use_container_width=True)

    st.subheader("Forward results")
    st.metric("Log likelihood  log P(y₁:T)", fmt_log(trace.loglik))
    if not np.isfinite(trace.loglik):
        st.warning("This sequence has zero likelihood under the model; filtering is undefined from the first impossible time on.")

    filt = np.where(trace.filtered_defined[:, None], trace.filtered, np.nan)  # NaN -> gap in plot
    fig = go.Figure()
    for j in (0, 1):
        fig.add_trace(go.Scatter(x=times, y=filt[:, j], mode="lines+markers", name=f"State {j}", connectgaps=False))
    if reveal:
        fig.add_trace(go.Scatter(x=times, y=states, mode="markers", name="True state (0/1)",
                                 marker=dict(symbol="x", size=10, color="black")))
    fig.update_layout(
        xaxis_title="Time t", yaxis_title="Filtered probability P(Sₜ = j | y₁:ₜ)",
        yaxis_range=[-0.05, 1.05], xaxis=dict(dtick=1), height=380, margin=dict(t=30),
    )
    st.plotly_chart(fig, use_container_width=True)

    table = pd.DataFrame(
        {
            "yₜ": obs,
            "P(Sₜ=0 | y₁:ₜ)": [f"{p:.4f}" if ok else "undefined" for p, ok in zip(trace.filtered[:, 0], trace.filtered_defined)],
            "P(Sₜ=1 | y₁:ₜ)": [f"{p:.4f}" if ok else "undefined" for p, ok in zip(trace.filtered[:, 1], trace.filtered_defined)],
            "log P(y₁:ₜ)": [fmt_log(v) for v in trace.log_norm],
        },
        index=pd.Index(times, name="t"),
    )
    st.dataframe(table, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="HMM Lab", layout="wide")
    st.title("HMM Lab")
    st.caption("Two-state binary hidden Markov model · simulation and the log-space Forward algorithm")

    pending = sidebar_params()
    if st.sidebar.button("Simulate", type="primary", key="simulate"):
        try:
            st.session_state["committed"] = run_simulation(pending)
        except ValueError as err:
            st.sidebar.error(f"Invalid parameters: {err}")

    run = st.session_state.get("committed")
    if run is None:
        st.info("Set parameters in the sidebar and click **Simulate** to generate a sequence.")
        return
    show_committed(run, pending)


main()

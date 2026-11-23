# HMM Lab

Interactive hidden Markov model explorer for BIOSTAT 615 (see [SPEC.md](SPEC.md)).

**Status:** early. The repository has two-state binary simulation with a seed, the log-space Forward algorithm and a minimal Streamlit app. Backward, Smoothing, Viterbi and the clickable trellis are not built yet.

## Setup

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
```

## Run the app

From the repository root:

```bash
python -m streamlit run app.py
```

1. Set the model parameters, sequence length (1–30) and seed in the sidebar.
2. Click **Simulate**.

The app then shows:

- the observations, with an optional reveal of the true hidden states
- the Forward log likelihood
- a plot and table of the filtered state probabilities

Edits in the sidebar are pending until you click **Simulate**. Until then, the displayed results keep the parameters that generated them. Showing or hiding the hidden states does not regenerate the sequence.

## Run tests

From the repository root:

```bash
python -m pytest
```

`tests/test_app.py` drives the app headlessly with Streamlit's `AppTest`.

## Usage

```python
from hmmlab import two_state_binary, simulate, forward

# P(S1=1)=0.5, switch probs (0->1, 1->0)=(0.1, 0.1), P(Y=1|S=0,1)=(0.2, 0.8)
model = two_state_binary(0.5, (0.1, 0.1), (0.2, 0.8))
states, obs = simulate(model, T=12, seed=615)   # same seed -> same output
trace = forward(model, obs)
trace.loglik      # log P(y_1:T)
trace.log_alpha   # (T, K) log P(y_1:t, S_t=j); row 0 is UI time 1
trace.filtered    # (T, K) P(S_t=j | y_1:t)
```

## Layout

- `app.py` is the Streamlit app. It only displays results and calls the `hmmlab` functions.
- `hmmlab/model.py` defines the `HMM` container and validation, the `two_state_binary` builder and the example preset.
- `hmmlab/simulate.py` runs seeded simulation.
- `hmmlab/forward.py` has the Forward algorithm with a full trace (`forward`) and a likelihood-only version (`forward_loglik`).
- `tests/test_forward.py` checks Forward against brute-force enumeration of all hidden paths for T ≤ 8. It also covers edge cases, simulation and input validation.
- `tests/test_app.py` has the app tests: committed state, persistence and pending edits.

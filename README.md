# HMM Lab

Interactive hidden Markov model explorer for BIOSTAT 615 (see [SPEC.md](SPEC.md)).

**Status:** early. Only the statistical core exists so far. It includes two-state binary simulation with a seed and the log-space Forward algorithm. There is no Streamlit app yet.

## Setup

Requires Python 3.10+.

```bash
python -m pip install -r requirements.txt
```

## Run tests

From the repository root:

```bash
python -m pytest
```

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

- `hmmlab/model.py` defines the `HMM` container and validation, the `two_state_binary` builder and the example preset.
- `hmmlab/simulate.py` runs seeded simulation.
- `hmmlab/forward.py` has the Forward algorithm with a full trace (`forward`) and a likelihood-only version (`forward_loglik`).
- `tests/test_forward.py` checks Forward against brute-force enumeration of all hidden paths for T ≤ 8. It also covers edge cases, simulation and input validation.

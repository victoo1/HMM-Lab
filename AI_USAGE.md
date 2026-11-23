# AI Usage Log

This project is built with an AI coding agent. This file records what the agent did and what a human has verified. The two are kept separate on purpose.

## Session 1: 2026-11-22

**Tool:** Claude Code (VS Code extension), model Claude Opus 5.5.

**Prompt given to the agent (summary):** "Read SPEC.md. For this session, implement only: (1) two-state binary HMM simulation with a reproducible seed, (2) the log-space Forward algorithm, (3) a brute-force enumeration test for a short sequence, (4) minimal README and an honest AI_USAGE.md. Keep the structure simple. Run the tests and fix failures."

### What the agent wrote

All code and docs in this session were written by the agent:

- `hmmlab/model.py`, `simulate.py`, `forward.py`, `__init__.py`
- `tests/test_forward.py`
- `README.md`, `requirements.txt` and this file

### Key decisions made by the agent

- **General core, two-state builder.** `HMM` accepts any K states and M symbols. `A` can be a K×K matrix or a time-varying (T−1)×K×K array, as SPEC.md requires. The two-state binary UI parameters go through `two_state_binary`.
- **Log-space with exact −∞.** `safe_log` maps log 0 to −∞ without warnings. SciPy's `logsumexp` was checked before use and returns −∞ for all-(−∞) inputs without warnings.
- **Forward trace.** It stores the candidate scores `a_{t-1}(i) + log A[i,j]` for every node so the future UI can show incoming edges from algorithm output. There is also a separate trace-free `forward_loglik` for later optimization.
- **Undefined filtering without NaN.** When a prefix has zero likelihood, `filtered` is set to 0 for that row and `filtered_defined` is set to False. This avoids dividing by zero.
- **Independent enumeration oracle.** The brute-force test sums over all K^t paths in ordinary probability space. It shares no code with the Forward implementation.

### Failures and corrections

- All 31 tests passed on the first run, so no code fixes were needed. They also pass with `-W error`, which turns warnings into errors.
- An environment issue: `python` on this machine is the Windows Store stub, so the agent ran the tests with Anaconda's interpreter (`~/anaconda3/python.exe`).

### Human verification

*To be filled in by the student.* Record what you checked yourself here. For example: reading the Forward recursion against SPEC.md, rerunning `pytest`, or hand-checking a preset value.

The agent checked one value by hand. For the preset at t = 1 with y₁ = 0, the filtered probability is P(S₁=0 | y₁=0) = 0.5·0.8 / (0.5·0.8 + 0.5·0.2) = 0.8, and the code reproduces it.

## Session 2: 2026-11-23

**Tool:** Claude Code (VS Code extension), model Claude Opus 5.5.

**Prompt given to the agent (summary):** "Add a minimal Streamlit app using the existing model, simulation and Forward functions. Let users configure parameters, length and seed, and click a button to simulate. Show observations, optional true hidden states, the Forward log likelihood and the filtered probabilities. Keep the sequence across display interactions. Store the simulated data and its parameters together in `st.session_state`, and apply edits only when Simulate is clicked. Update requirements, README and AI_USAGE. Run the tests and fix regressions."

### What the agent wrote

- `app.py` (new)
- `tests/test_app.py` (new)
- Updates to `requirements.txt`, `README.md` and this file

`hmmlab/` was not changed.

### Key decisions made by the agent

- **One committed record.** Clicking Simulate stores a single `st.session_state["committed"]` dict holding `params`, `states`, `obs` and the Forward `trace`. Everything shown on the page comes from that record. Forward runs once per simulation, not on every rerun.
- **Pending edits.** The sidebar widgets hold pending values. If they differ from the committed parameters, the page shows a notice and keeps the old results. The agent chose plain widgets over `st.form` so this difference can be detected.
- **Probability inputs.** These are number inputs bounded to [0, 1] with step 0.01, so the exact values 0 and 1 are allowed. The sequence length is limited to 1–30 (default 12), and the seed defaults to 615.
- **Undefined filtering.** The plot uses gaps where `filtered_defined` is False, and the table shows "undefined". In practice, data simulated from a model is never impossible under that same model.
- **Pinned versions.** The new pins match the versions installed in the developer's Anaconda environment: pandas 2.2.3, plotly 5.24.1 and streamlit 1.45.1.

### Failures and corrections

- No regressions. The original 31 tests and 5 new app tests pass (36 total).
- The first draft of one app test was meant to check the −∞ display. That case cannot happen with simulated data, so the agent rewrote it as a check on a deterministic model.
- Smoke launch: `streamlit run app.py --server.headless true` started, and `/_stcore/health` returned HTTP 200. The agent did not inspect the page visually in a browser.

### Human verification

*To be filled in by the student.* For example:

- Open the app and simulate.
- Edit a parameter and confirm the results don't change until you click Simulate.
- Toggle the hidden-state reveal and confirm the sequence stays the same.

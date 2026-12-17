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

## Session 3 — 2026-12-16, Codex desktop

The student asked Codex to inspect the project, compare the static Pyodide proposal with the native Python plan and prepare a Claude Code handoff. The student chose to retain FastAPI and Render. Codex updated SPEC.md and drafted CLAUDE_PROMPT.md. These are planning artifacts. No new lab or deployment was demonstrated.

The default Windows Python launcher failed. The myenv interpreter lacked pytest. Running `& "$HOME/anaconda3/python.exe" -m pytest -q` in PowerShell returned **36 passed in 6.14s** in the baseline review. This was an agent-run check. No student-run test was established by this exchange.

The student then supplied the course documentation rubric. Codex preserved the first two entries here and drafted a concise AI_USAGE.md. Earlier personal checks remain unconfirmed.

## Session 4 — 2026-12-16 (from 21:10 ET), Claude Code (VS Code extension), model Claude Opus 5.5

**Prompt (excerpt, pasted by the student):** "You are the lead software engineer and statistical computing developer for my BIOSTAT 615 final project, HMM Lab. Before making any changes, read … CLAUDE_PROMPT.md … SPEC.md … AI_USAGE.md … docs/agent-notebook.md … README.md. … Work autonomously through all milestones. … Do not push to GitHub, publish or deploy externally without my explicit approval."

### 4a. Baseline and environment (21:10–21:20 ET)

- `& "$HOME/anaconda3/python.exe" -m pytest -q` → **36 passed in 6.59s** (agent-run).
- Gaps found: Node.js/npm and Docker are not installed; FastAPI is not installed. Agent downloaded a portable Node v26.15.0 to `~/tools/` (not system-wide) and created `.venv` from Anaconda with `--system-site-packages`, installing fastapi 0.124.4 and uvicorn 0.38.0. Docker remains unavailable, so the image cannot be built locally.
- Created CLAUDE.md, PLAN.md, PROGRESS.md.

### 4b. Backward, Smoothing, Viterbi (M1)

- New `hmmlab/inference.py` with traced Backward (outgoing terms), Smoothing, Viterbi (candidates, pointers, `-1` for no pointer, lowest-index ties via `np.argmax`), plus a trace-free log-space Forward–Backward core and pairwise posteriors for EM/fitting.
- `tests/test_inference.py`: an exhaustive path-enumeration oracle (probability space, no shared code) for suffix likelihoods, marginals, pairwise posteriors, Viterbi score and optimality; homogeneous and time-varying, K=3, T=1, ties, unreachable nodes, impossible sequences.
- **Wrong turn 1 (test seeding):** the first draft seeded fixtures with `hash((kind, T, K, M))`. String hashing is randomized per Python process, so fixtures were not reproducible. Replaced with `default_rng([kind == "tv", T, K, M])`.
- **Wrong turn 2 (oracle too strict):** with the new seeds one case failed: Viterbi path ≠ enumerated argmax, although scores matched to 1e-10. Diagnosis: the two paths use the same factors in a different order (mathematically tied), and floating point separated them by one ulp (`0.0002203965894737131` vs `…315`). The recursion was correct; the oracle now accepts any path within 1e-9 relative of the optimum.

### 4c. Covariate model, fitter, performance fix

- New `hmmlab/covariate.py`: stable log-sigmoid transitions, simulation, negative log-likelihood with an **analytic gradient from Forward–Backward pairwise posteriors**, L-BFGS-B from the three SPEC starts with recorded accepted iterates, boundary flags, conditional likelihood slice.
- Gradient vs central finite differences: max abs diff 2.1e-7 (T=500).
- **Performance failure:** first T=500 fits took 23–29 s. Profiling showed `scipy.special.logsumexp` costs ~0.6 ms per call on a 2×2 array. A custom max-shift `lse` cut T=500 fits to 0.9–1.3 s with identical estimates; it was later replaced by `np.logaddexp.reduce` (~12 µs vs ~120 µs per call), which made EM tests on T=4000 practical. A test checks agreement with SciPy at rtol 1e-12 including −∞.
- **Wrong turn 3 (tests):** two tests used `np.errstate(all="raise")`, which trapped harmless underflow of negligible terms inside log-sum-exp; changed to trap divide/invalid/overflow only. A T=2 invalid-input fixture was rejected for non-identifiability first (one outgoing covariate is always "constant"), which is correct behaviour; the fixture was fixed. A slice test assumed a centred grid but the T=100 fit had β01 at the +8 bound, so the grid was clipped; test moved to an interior T=500 fit, plus a clipping test.

### 4d. Monte Carlo study (SPEC §8) — actual runs

- `hmmlab/study.py`, `experiments/run_monte_carlo.py`, `experiments/summarize.py`. Seeds: `SeedSequence(615, spawn_key=(scenario, replicate))`.
- Pilot: `.venv/Scripts/python.exe experiments/run_monte_carlo.py --reps 10 --workers 8 --out data/monte_carlo/pilot` → 40 records in 4.44 s.
- Full: same with `--reps 100 --out data/monte_carlo/full` → **400 records in 30.31 s** wall clock (8 workers). Re-running the command reported 0 to run (resume works). Pilot estimates are identical to the first 10 replicates of the full study.
- Observed: 400/400 converged; boundary hits among successes 79/100 (T100 low), 8/100 (T100 high), 18/100 (T500 low), 0/100 (T500 high).

### 4e. EM and stability engines

- `hmmlab/em.py`: multi-start Baum–Welch, zero-count row retention, decrease reporting, label alignment (exhaustive permutation for K ≤ 7, Hungarian on emission rows otherwise). `hmmlab/stability.py`: naive vs log Forward, first subnormal / underflow / impossible times.
- One M-step compared with expected counts from full path enumeration (K,M,T) ∈ {(2,2,6),(3,2,5),(2,3,6)}: match at rtol 1e-10.
- **Bug found by tests:** `stability.compare` used `np.where` with both branches evaluated, giving `-inf - -inf` (RuntimeWarning under `-W error`) on impossible sequences. Fixed by computing differences only where both values are finite.
- Preset model, T=5000, seed 615: naive prefix first subnormal at UI t=1134, first 0.0 at t=1209 where the stable log likelihood is −751.54.
- `.venv/Scripts/python.exe -m pytest -q -W error` → **108 passed in 21.10s**.

## Template for the next entry

- Date, tool, model if visible, task and short prompt excerpt or labeled summary
- Actual changes and links to code, commit or redacted transcript
- Unexpected result, how it was detected, correction and remaining limitations
- Agent checks with command, outcome and timing when available
- Student decisions or checks explicitly reported by the student
- Next step and any work still running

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

### 4f. Real-data decision and backend (M2, Lab 5 data)

- **Decision (agent, flagged for the student):** SPEC §9 suggests a broad-market index. FRED's SP500/DJIA/NASDAQ series carry vendor copyright notices that prohibit redistribution, and SPEC forbids a live API at runtime, so the agent bundled public-domain NOAA GHCN-Daily precipitation for station USC00200230 (ANN ARBOR U OF MICH), 2015–2024, and wrote `scripts/fetch_market.py` as a local-only, gitignored market example. Checked: 3,653 days, no missing PRCP, 507 trace days, no quality flags.
- **Performance wrong turn:** first real-data EM (5 starts, T=3653) took 84 s and hit max_iter=500. The agent replaced the trace-free Forward–Backward with a log-semiring prefix scan expecting a large speedup; it was *slower* (117 s). Profiling showed the batched `logaddexp.reduce` costs as much as the loop. An elementwise accumulation variant helped about 2×. The scan was kept because tests show it equals the loop (rtol 1e-11), but the real gain was modest. The remaining slowness is genuine: one emission probability drifts toward 0 (0.067 → 0.0028 over 500 iterations), where EM converges sublinearly. Resolution: tol 1e-4 for the application, precomputed default fit with a test that it equals a fresh fit.
- Default fit: start 0 converged at iteration 618 (ℓ = −2437.2804); start 1 stopped at iteration 8 at ℓ = −2523.44 (a poor stationary point), which the UI shows as an argument for multiple starts.
- `backend/`: Pydantic schemas with limits, request-ID echo, structured 404/422/500 JSON, bounded concurrency for heavy endpoints, SPA fallback. `tests/test_api.py` parses responses with a strict JSON parser that rejects NaN/Infinity.
- A third-party DeprecationWarning from Starlette's TestClient failed `-W error`; the agent added `pytest.ini` with `filterwarnings = error` plus one targeted ignore.
- `.venv/Scripts/python.exe -m pytest -q` → **132 passed in 34.13s**.

### 4g. Frontend and Lab 1 (M3)

- Installed packages turned out to be newer than the agent's training knowledge (React Flow 13, TypeScript 7, Vite 8, Vitest 5); APIs were checked in `node_modules` type definitions rather than assumed.
- Type error: `@types/plotly.js-dist-min` conflicted with types now bundled in `plotly.js-dist-min` 4.x. The agent removed the `@types` package.
- Early production smoke (SPEC §13): FastAPI served `/model`, `/learning`, `/application/` (SPA fallback), assets and a JSON 404 for `/api/nope`; warm preset inference 3 ms over curl.
- Browser checks: Playwright 1.66 installed in the venv, driving the locally installed Chrome (`scripts/smoke_browser.py`). First Lab 1 run: 4/5 passed. The failure was the test, not the app: a union locator matched several elements. A second failure came from Python reading UTF-8 source files with the Windows default **GBK** codec while patching; every project file read/write now specifies UTF-8.
- Screenshot review found the selected trellis node scrolled out of view for T=12; fixed with scroll-into-view.
- **Git mistake:** the original `.gitignore` had no trailing newline, so the appended `frontend/node_modules/` fused with `.env`, and `node_modules` was committed. The agent caught it in the commit output, fixed `.gitignore` and amended its own unpushed commit (`git show --stat HEAD | grep -c node_modules` → 0).

### 4h. Labs 2–5, frontend tests, release preparation

- Full browser smoke, first run: 8/10. Both failures were over-broad text locators (case-insensitive substring matches). The agent also noticed that the Lab 3 slice check passed without computing a slice (it waited for a card title), and tightened it to wait for "grid computed in". Final: **10 passed, 0 failed, no console errors** at 1440 px; Lab 1 also 5/5 at 390 px.
- **Misleading figure caught in screenshot review:** Lab 4 captions said boundary hits were orange, but Plotly box traces ignore per-point color arrays, so every point was navy. The plot was rebuilt with separate scatter traces; the screenshot confirmed orange diamonds at ±8.
- The Lab 4 discussion text was initially a hard-coded claim ("both length and separation reduce error"). It is now generated from the committed summary (mean RMSE: T100 low 5.011 → T500 low 2.465; T100 high 1.526 → T500 high 0.338).
- The Lab 5 screenshot showed the smoothed probability jumping with each observation. Reason: regime 0 has P(wet) = 0.0012, so the state is nearly determined by the observation. A data-driven note now explains this in the UI and the README.
- Vitest: 18 tests (selection, CSV, `useRun` stale success/stale error/retry, Lab 1 preset/view switching/keyboard/traceback/error-retry, LSE). Auto-cleanup needed `globals: true`. Observed quirk: the first Vitest run after editing `vite.config.ts` failed to collect suites (`Cannot read properties of undefined (reading 'config')`); immediate reruns and a cold-cache run passed. Cause not determined.
- Benchmark (`scripts/benchmark.py` → docs/performance.md): cold start 2.45 s; warm preset inference 0.003 s; EM T=500 0.557 s; covariate T=500 0.108–0.137 s; slice 15×15 0.490 s; one-year weather refit 1.909 s; full-decade weather refit 41.8 s (single run, slow case documented).
- Streamlit fallback: `streamlit run app.py --server.headless true` → `/_stcore/health` 200.
- Not done by the agent: Docker build (Docker not installed), CI run, deployment, push (approval required).

### 4i. Release checks and resume point (session 4 end)

- Fresh clone of commit 1d95f38 into a scratch directory, new venv from Anaconda Python 3.13 **without** system site packages: `pip install -r requirements.txt` (512 s) → `pytest -q` **132 passed in 107.69s**; `npm ci`, `npm run typecheck` clean, Vitest **18 passed**, `npm run build` OK; `run_monte_carlo.py --reps 2 --workers 4` wrote 8 records (8/8 converged) and `summarize.py` ran. Later commits changed only docs and the smoke script.
- Added a browser check for a 100-row CSV upload with a covariate (windowed trellis). Final browser smoke of the production build: **11 passed, 0 failed, no console errors**.
- Final local runs: `pytest -q` → 132 passed in 32.34s; Vitest → 18 passed.
- Not run: Docker build, CI, deployment, push (need Docker or approval). Not done: video, submission, student verification and reflection in AI_USAGE.md.
- Uncommitted on purpose: the student's pending edits to SPEC.md and AI_USAGE.md (AI_USAGE.md now also has the agent's session-4 additions) and the untracked CLAUDE_PROMPT.md, left for the student to review and commit.
- **Resume point:** review the dataset deviation (weather instead of market) and the MIT license placeholder; approve or decline push and Render deployment; if deployed, verify the public URL in a fresh browser and run `scripts/smoke_browser.py --base <url>`.

## Session 5 — Cross-agent review: Codex audit findings verified and fixed by Claude Code (2026-12-16, from about 22:15 ET)

- **Tool and model:** Claude Code in VS Code, model Claude Opus 5.5 (same session, continued after a context summary). The findings came from an independent audit by Codex that the student ran separately and pasted into the session; the Codex model identifier was not given to the agent. Student instruction (summary): verify each finding independently, fix with regression tests, keep NOAA weather as the primary real-data case, preserve the market script and document its limits, rerun every check, record the episode, commit locally, do not push or deploy.

### 5a. Findings, independent verification and corrections

1. **Stale likelihood slice (Lab 3) — confirmed.** `SliceCard` stayed mounted when a new covariate fit arrived, so its `useRun` state kept the previous fit's surface; a slice request pending for the old fit could also land under the new fit. Fix: the card is keyed by a per-response fit id (`frontend/src/pages/Learning.tsx`), and `useRun` now aborts its pending request and ignores late results on unmount (`frontend/src/api/useRun.ts`). Regression tests `frontend/src/pages/Learning.test.tsx`: (i) compute slice, change seed, refit → old surface gone, new slice request uses the new fit's θ and x; (ii) slice pending, refit → request aborted and its late result not shown. **Both tests were run against the unfixed component (key removed) and failed (2/2), then passed with the fix.** A browser check was added to `scripts/smoke_browser.py` ("refit with new seed clears slice").
2. **Extreme-covariate underflow — confirmed.** Reproduction (π = [1, 0], B = I, y = [0, 1], θ = [0, −1, 0, 0], x = [1000, 0]): `covariate_model` exponentiated the stable log transitions, exp(−1000) = 0.0, and Forward/Backward/Viterbi returned **−inf**. The optimizer objective was not affected (it already stayed in log space); the inference endpoint, Lab 1 covariate uploads and the model object were. Fix: `HMM` accepts an optional exact `log_A` (validated: same shape, entries in [−inf, 0], rows log-sum-exp to 0, consistent with A) and exposes `log_transitions(T)`; Forward, Backward, Viterbi and the inference payload use it; `covariate_model` passes `transition_logs` directly. No epsilon clipping: a structural zero still gives −inf (tested). After the fix the reproduction gives log L = **−1000.0** from Forward, Backward and Viterbi, path [0, 1], and the API reports `possible: true`. Tests: 4 new in `tests/test_covariate.py`.
3. **EM truth validation — confirmed, and broader than reported.** Probing `/api/em/fit` with 22 malformed `truth` values: 2 returned **500** (A as an object; a 3 × 2 B for K = 2), 11 already returned 422, and 9 invalid inputs were **silently accepted with 200** (negative entries, rows not summing to 1, π summing to 1.4, A null/scalar/1-D/3-D, B 1-D, a null entry). Fix: `truth` is a typed schema (`TruthParams`: lists of finite probabilities in [0, 1], extra keys forbidden), and `_validate_truth` checks K × K / K × M shapes, row sums and π before the fit runs (no wasted computation). Errors are structured 422s with `fields` locating `truth.A`, `truth.B` or `truth.pi`. Tests: 18 parametrized malformed cases plus valid truth without π and with inferred M.
4. **API contract — confirmed.** FastAPI warned "Duplicate Operation ID api_not_found_api__rest__delete": the `/api/{rest}` JSON-404 fallback registered five methods under one id; no operation documented a response schema. Fix (documentation only, no runtime change): the fallback is excluded from the schema; operation ids are the handler names (`inference`, `em_fit`, …); `backend/responses.py` documents each 200 body and the shared `ErrorResponse` for 422/404/503/500. Because these models are not applied at runtime, a test validates a real response from every endpoint against its documented model (with extra top-level fields forbidden), and another fails on any OpenAPI warning or duplicate id. Full nested response typing was not attempted (release risk).
5. **Real-data application.** NOAA Ann Arbor precipitation stays the primary case. `scripts/fetch_market.py` is preserved; its docstring, README.md and data/applications/README.md now state its limits (sample depends on retrieval date, network needed, not tested, the one recorded run ended at max_iter without converging, multi-day returns after holidays, sign encoding). The script now prints a warning when EM has not converged. It was not rerun (needs a live download).

### 5b. Checks after the fixes (agent-run)

- `pytest -q` → **157 passed in 35.33s** (132 before + 25 new). After a final import tidy in `backend/main.py`, rerun → **157 passed in 224.07s**. The wall time varied widely between runs this session (35 s to 224 s; `tests/test_api.py` alone 2.8 s for a subset, 148 s in full) with no code change in between that would explain it; likely machine load, not investigated.
- `npm run typecheck` clean; Vitest **20 passed** (18 + 2); `npm run build` OK (the existing rolldown "module level directive" warning remains).
- Browser smoke of the rebuilt production frontend via FastAPI: **12 passed, 0 failed, no console errors** (adds the refit check).
- Streamlit fallback: `/_stcore/health` 200, and `AppTest` ran `app.py` with 0 exceptions.
- **Vitest cache quirk reproduced:** the first Vitest run in this session failed to collect *all six* test files with `Cannot read properties of undefined (reading 'config')`. After moving `node_modules/.vite`, `.vitest` and `.vitest-cache` aside (to the scratchpad), the suite passed, and three further warm-cache runs passed. Root cause still unknown; workaround: clear those cache folders.
- Not done: Docker build, CI, deployment, push (Docker missing; approval withheld by the student).

## Session 6 — Release: publication and deployment (2026-12-16, from about 22:50 ET)

- **Tool and model:** Claude Code in VS Code, Claude Opus 5.5. **Student instruction (summary):** the student reported that Codex independently reviewed commit 13d80d6 and reran the suites (157 Python, 20 frontend tests passed). The student approved GitHub publication and Render deployment (free plan only, no payment details), accepted the NOAA precipitation dataset as the primary application, and asked for SPEC/AI_USAGE updates, a pre-publication check, CI monitoring and verification of the live URL.

### 6a. Release preparation

- **License:** the agent could not establish the copyright holder from the repository (GitHub user `victoo1`, commit author "j mz") and asked. The student answered "Mingzhang Jiang", so LICENSE now reads `Copyright (c) 2026 Mingzhang Jiang`.
- **SPEC.md:** the student's pending edits are preserved, and section 9.1 now records the approved weather-dataset decision. Statistical scope is unchanged (two-state categorical HMM via shared EM, Viterbi, smoothing, durations, labels by P(wet)), and the market script is local-only. The Section 10 endpoint list notes the weather endpoint.
- **AI_USAGE.md:** the six episodes became five. The architecture/Pyodide comparison and the baseline reproduction moved into a "Tools, workflow and division of labor" section, which now also describes task specification, multi-step management (CLAUDE.md, PLAN.md, PROGRESS.md, notebook) and review levels. The Codex review is kept as episode 5. The student's personal verification and reflection prompts are unchanged.
- **Pre-publication scan** (agent-run):
  - Checked 102 tracked files for secret patterns (API keys, tokens, private keys, `.env`), local user paths and e-mail addresses: no matches other than prose about secrets and a test docstring.
  - Checked for caches and build output: no `__pycache__`, `node_modules`, `dist` or Vite/Vitest caches are tracked.
  - The one tracked build artifact, `frontend/tsconfig.tsbuildinfo`, is now untracked and ignored, along with `.claude/settings.local.json`.
  - The largest tracked files are the five screenshots (≤ 544 KB) and the precomputed weather fit (428 KB).
  - `.vscode/settings.json` (the student's conda preference, committed in 18dab81) was kept.
- CLAUDE_PROMPT.md is now committed alongside SPEC.md and AI_USAGE.md, at the student's request.

### 6b. Publication, CI and deployment

- **Push:** `git fetch` showed origin/main at 18dab81 and local main 10 commits ahead with no divergence. Pushed 18dab81..e2df149 with the existing Git credential manager; no new credentials were requested or stored.
- **CI, first run** (run 49972811666, commit e2df149): **success on the first attempt.** The python job (pip install, pytest, 2-replicate study), the frontend job (npm ci, typecheck, Vitest, build) and the docker job (image build, container serves health, UI route and preset inference) all passed. Status was read from the public GitHub API, since `gh` is not installed. Per-test counts inside the CI logs were not read, because job logs require authentication.
- **Render:** there was no Render CLI or API key on the machine, so the agent asked the student to create the Blueprint from `render.yaml` (free plan, no payment details). The student reported "Deployment successful" with URL https://hmm-lab.onrender.com.
- **Production verification of the first deploy (e2df149), agent-run:**
  - Health 200 (`frontend_built: true`). All five lab routes returned HTML on direct load. Unknown `/api` paths returned a JSON 404. Both static assets returned 200 (JS 5.4 MB, CSS 85 KB).
  - Live API results compared field by field with the local engine: identical except for last-digit floating-point differences (Linux container vs Windows, ≤ 1e-9 relative).
  - Browser smoke 12/12 passed at both 1440 px and 390 px.
- **Failure found in production:** a passing smoke run at 390 px did not prove the layout, so the agent measured page width. `/numerical` was **454 px wide on a 390 px screen**. The single-column CSS grid sized itself to the widest KaTeX display block instead of letting that block scroll. Fix: `grid-cols-[minmax(0,1fr)]` on every lab page. The agent added a smoke check, "no horizontal page overflow" (Lab 2 measured after running the comparison). It **failed on the live build** (`/numerical: 454 > 390`) and passed locally at 390 and 1440 px. Committed as 8b896e6; CI run 49975806662 succeeded (all three jobs).
- **Redeploy:** `render.yaml` has `autoDeploy: false`, so the student started a manual deploy of the latest commit and reported it live. The live bundle hashes (`index-57tntXfp.js`, `index-BVcUTbPa.css`) match the local build of 8b896e6.
- **Production verification of 8b896e6, agent-run:**
  - Health, routes, refresh and the JSON 404 behave as before.
  - Nine representative computations match the local engine with 0 mismatches beyond last-digit floating point. They include: preset log L −3.098811, smoothed P(S₁=1) 0.6245 vs filtered 0.2; first subnormal t = 1134 and underflow t = 1209; covariate fit converged; the extreme covariate gives log L −1000.0 and possible; the study has 400 records; the weather default fit has log L −2437.2804; the malformed truth returns a 422 `invalid_truth`.
  - Browser smoke **13/13 at 1440 px and 13/13 at 390 px**, no overflow, no console errors.
  - Screenshot review of Lab 2 at 390 px: the page fits and the wide equations scroll inside their cards.
- **Not verified:** cold-start time after Render idles the free service (the service was warm during all checks); the student's own check of the live site; the video and the course submission.

## Template for the next entry

- Date, tool, model if visible, task and short prompt excerpt or labeled summary
- Actual changes and links to code, commit or redacted transcript
- Unexpected result, how it was detected, correction and remaining limitations
- Agent checks with command, outcome and timing when available
- Student decisions or checks explicitly reported by the student
- Next step and any work still running

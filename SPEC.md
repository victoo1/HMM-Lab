# HMM Lab — Project Specification

**Course:** BIOSTAT 615, Track A — Interactive Web Application<br>
**Final deadline:** December 17, 2026, 3:30 PM ET<br>
**Repository:** https://github.com/victoo1/HMM-Lab

## 1. Mission and agent instructions

Build a unified interactive statistical computing laboratory for hidden Markov models (HMMs). Users should be able to simulate data, inspect dynamic programming, understand numerical stability, learn unknown parameters, evaluate estimation through Monte Carlo experiments, and apply the same methods to real observations.

The project is an educational scientific software artifact, not a general-purpose inference framework or a trading system. Implement the statistical algorithms directly rather than wrapping an existing HMM package. Use NumPy and SciPy for numerical primitives and optimization.

Inspect the existing repository, tests and Streamlit application before editing. Preserve verified functionality and reuse the existing Python engine where possible. Keep the existing Streamlit app as a fallback until the replacement passes smoke tests. Do not overwrite unrelated work. Maintain a checklist of implemented, verified, incomplete and deferred features. Never fabricate test results, datasets, benchmark results or development history.

## 2. Architecture

- Frontend: React, TypeScript, Vite, Tailwind CSS, React Flow for trellises, Plotly.js for statistical plots, and KaTeX for mathematical notation. Bundle fonts and assets with the frontend.
- Backend: FastAPI, Pydantic, Python, NumPy, SciPy.
- Statistical engine: framework-independent `hmmlab` package shared by all pages, scripts and tests.
- Testing: pytest, Vitest, browser smoke tests; GitHub Actions for automated checks.
- Deployment: target a single Render service built from a multi-stage Dockerfile; FastAPI serves the compiled React assets and same-origin `/api` endpoints. Provide local development commands. GitHub Pages alone cannot execute the Python backend. If public deployment fails, document the actual reason and retain a reproducible local launch.
- No authentication, database, paid API, or external service is required at runtime.

Use native Python for all HMM computation. Maintain one production architecture. Do not build a parallel Pyodide runtime, port the engine to JavaScript, or target GitHub Pages for the application. Keep Streamlit runnable as a local fallback. A hosting failure should leave a tested local React/FastAPI launch available.

## 3. User experience

Use five coherent navigation sections, not eight disconnected demos:

1. Model & Inference — simulate, upload and inspect observations.
2. Numerical Computing — understand stable computation.
3. Learning & Optimization — estimate parameters and inspect optimization.
4. Statistical Evaluation — assess parameter recovery.
5. Real-world Application — fit and interpret an actual dataset.

Provide a ready-to-use example, clear mathematical notation, explanatory tooltips, accessible controls, responsive layouts, loading/error/empty states, and consistent state colors. Separate editable model inputs from committed data/results. Explicit Run buttons trigger expensive computations. Prevent stale asynchronous responses from replacing newer results. Never display simulated hidden states as inferred states.

### Visual and interaction design

Use a light, restrained academic layout with navy text, consistent state colors, readable contrast and clear labels. Pair color with symbols or line styles. Keep the trellis prominent in Lab 1. Link the selected node, table cell, plot marker and KaTeX recurrence with actual numerical substitutions. Provide keyboard selection, visible focus and a readable text equivalent. On narrow screens stack controls and allow the trellis to scroll without clipping formulas.

Give each lab a usable starting example, a primary action and a short interpretation of the output. Label simulated truth separately from inferred quantities. Keep the previous result visible and clearly identified when inputs change. Avoid placeholder charts, decorative animation and inactive controls.

## 4. Shared statistical contract

Use UI times 1 through T and zero-based Python indices. Let `A[t,i,j] = P(S[t+1]=j | S[t]=i)` in zero-based indexing. Accept homogeneous K×K or time-varying (T−1)×K×K transitions and K×M categorical emissions internally. The primary simulator uses K=M=2; the engine and EM support general K and M. Validate shapes, finite inputs, probability bounds, row sums and observation indices. Support deterministic probabilities and T=1.

Compute in natural-log space with log(0) = −infinity. Use stable log-sum-exp. With e_t(j)=log P(Y_t=y_t | S_t=j):

- Forward: a_1(j)=log pi_j+e_1(j); a_t(j)=e_t(j)+LSE_i(a_{t−1}(i)+log A_{t−1}[i,j]). Log likelihood = LSE_j(a_T(j)). Filtering normalizes each finite Forward row.
- Backward: b_T(i)=0; b_t(i)=LSE_j(log A_t[i,j]+e_{t+1}(j)+b_{t+1}(j)).
- Smoothing: normalize a_t(j)+b_t(j) over j and exponentiate.
- Viterbi: replace LSE with max, retain predecessor pointers, choose the lowest index on ties, and trace back from the best terminal state.

Impossible prefixes have undefined filtering; impossible complete sequences have undefined smoothing and decoded paths. Unreachable nodes have no pointer. Represent nonfinite values in JSON with null plus explicit status/masks, never invalid JSON NaN or Infinity. Provide structured traces and a separate likelihood-only Forward path for optimization.

## 5. Lab 1 — Model & Inference

### Simulation and input

Expose initial state probability, two switching probabilities, two emission probabilities, seed, and sequence length (1–30 for the trellis; default 12). Derive complementary probabilities. Generate observations and optional revealed true states. Support CSV with an `observation` column and optional `covariate` column; preserve row order, validate values, and explain that x_t controls the outgoing transition t→t+1 (last row has no outgoing transition). For long uploads show a selected window rather than rendering every node. Uploaded data has no ground-truth states unless explicitly supplied and validated.

Preset: pi=(0.5,0.5), switching probabilities=(0.1,0.1), P(Y=1|S=0,1)=(0.2,0.8), observations=(0,1,1,1,1). Open at time 1, state 1; demonstrate filtering versus smoothing.

### Interactive inference

Implement Forward, Backward, Smoothing and Viterbi views. Maintain one canonical selected (time,state) across views. Clicking a trellis node or table cell updates the time/state controls, chart marker and worked recurrence. Show incoming candidates and log-sum-exp for Forward, winning predecessor for Viterbi, outgoing terms for Backward and normalization for Smoothing. Use actual trace values, not separately reconstructed illustrative numbers. At boundaries explain initialization/termination. Provide reverse computation stepping for Backward and independent progressive Viterbi traceback. Plot filtering and smoothing probabilities, log suffix likelihoods and log best-prefix scores with correct labels. Impossible scores appear as gaps and explanatory text.

Acceptance: the preset works immediately; all four views agree with independent enumeration; selection persists across views; changing display settings never resimulates data.

## 6. Lab 2 — Numerical Computing

Compare naive probability-space Forward and stable log-space Forward on exactly the same model and seeded observations, with lengths up to 5,000. Plot log likelihood over time and identify the first floating-point underflow (naive zero while the stable log likelihood is finite). Distinguish mathematical zero likelihood from numerical underflow. Explain log-sum-exp and show a worked example. Do not add epsilon to impossible events merely to avoid zeros.

Acceptance: short positive-probability sequences agree within tolerance; a long positive-probability preset demonstrates underflow; deterministic impossible sequences are correctly distinguished.

## 7. Lab 3 — Learning & Optimization

### 7.1 Baum-Welch EM

Implement categorical homogeneous HMM training using Forward-Backward responsibilities gamma and pairwise responsibilities xi. Update pi, transition rows and emission rows from expected counts. Support fixed or learned initial distribution; default to learning it for simulated training. Use seeded strictly positive initialization, configurable iteration limit and tolerance, and deterministic multiple starts (default three). Retain previous rows when expected counts are zero and document this behavior. Handle impossible sequences and failed starts explicitly. Do not silently clip likelihood decreases; report decreases beyond numerical tolerance.

Display observed-data log likelihood per iteration, convergence status, parameter heatmaps, iteration slider, estimated versus true parameters for simulated data, and decoded states. Account for label switching when comparing simulated truth: align estimated states using a permutation minimizing parameter discrepancy (exhaustive for small K or Hungarian assignment with a documented cost). Do not use truth in fitting. Default to two states and binary observations; support categorical M in the engine.

### 7.2 Covariate-dependent HMM

For outgoing transition covariate x_t, define q01=logistic(alpha01+beta01*x_t), q10=logistic(alpha10+beta10*x_t), and A_t=[[1−q01,q01],[q10,1−q10]]. Use stable log-sigmoid formulas. Simulate independent standard normal covariates. Default truth=(-1,0.8,-0.8,-0.6), pi=(0.5,0.5), emission probabilities for Y=1=(0.15,0.85) (high separation) or (0.35,0.65) (low separation).

Estimate only the four transition coefficients using observed-data Forward likelihood, fixing pi and emissions. Require T≥2 and finite covariates; reject constant covariates for four-coefficient fitting as non-identifiable. Minimize negative log likelihood with L-BFGS-B, bounds [-8,8], and deterministic starts (0,0,0,0), (-1,0,-1,0), (-1,-0.5,-1,0.5). Select the best converged finite solution; report failure if none exists. Flag coefficients within 1e-4 of bounds. Share settings between live fitting and offline experiments. Never pass simulated states or truth into the optimizer.

UI: select T=100 or 500, emission separation and seed; simulate and fit on demand. Display true and fitted switching curves, coefficients, log likelihood, runtime, convergence and boundary status.

### 7.3 Optimization diagnostics

Integrate optimization visualization into this lab rather than building an unrelated optimization playground. Record actual accepted L-BFGS-B iterates and objective values for each start. Compare starts and final outcomes. Plot a two-dimensional likelihood slice over a selected coefficient pair while holding remaining coefficients fixed at the fitted values. Label it as a conditional slice, not a profile likelihood or full four-dimensional surface. If plotting projected iterates on the slice, explain that their actual objective may differ because other coefficients changed. Bound grid resolution and compute only on explicit request.

Acceptance: EM likelihood is nondecreasing within tolerance on well-conditioned fixtures; estimates are valid stochastic matrices; covariate fitting reports actual optimizer outcomes; displayed traces correspond to actual iterations.

## 8. Lab 4 — Statistical Evaluation

Run a reproducible offline 2×2 Monte Carlo parameter-recovery study using the covariate model in section 7.2:

| Sequence length | Emission separation | Replications |
|---|---|---:|
| 100 | Low | 100 |
| 100 | High | 100 |
| 500 | Low | 100 |
| 500 | High | 100 |

Use master seed 615 and independent deterministic NumPy SeedSequence streams per scenario and replicate. Hold truth and optimizer settings fixed. Provide a CLI with configurable replication count and worker count, resumable per-replicate output, and documented full-run command. Parallelize independent fits when resources permit. Store one record per attempted fit with scenario, seed, coefficients, likelihood, convergence, boundary flag and runtime. Do not discard failed fits from attempted counts.

For successful fits (including boundary hits), report bias and RMSE for each coefficient; report failure rate over all attempts and boundary rate among successes. Show denominators and undefined summaries when no fit succeeds. Compare the four distributions with truth markers, summary tables, convergence diagnostics and downloadable actual records. Discuss whether length and emission separation improve recovery based on observed results, not assumed outcomes.

Run offline and commit actual result files plus metadata; the web app reads precomputed results. If 400 fits cannot finish before submission, commit an explicitly labeled pilot with actual counts and a reproducible full-run command. Never present pilot data as a completed 400-fit study.

## 9. Lab 5 — Real-world Application

Implement one complete, reproducible real-data case rather than several shallow examples. Default: financial market regime exploration using a historical broad-market index series from an accessible source whose terms permit the intended use. Record source URL, retrieval date, date range, preprocessing, attribution and redistribution terms. If redistribution is not permitted, provide a documented fetch script or use a suitably licensed alternative dataset. Do not invent data or silently substitute simulated observations.

Sort dates, validate prices, calculate daily returns, encode positive versus nonpositive returns, and fit a two-state categorical HMM using the shared EM engine. Show price/return series, inferred state segments, smoothed probabilities, Viterbi path, estimated transition/emission matrices and expected state durations 1/(1−A_ii), including infinite duration for absorbing states. Label states by estimated positive-return emission probability, not unsupported bull/bear ground truth. Explain that binary encoding loses return magnitude and that full-sample smoothing is retrospective, not a predictive trading strategy.

Provide a bundled legally redistributable snapshot or documented reproducible retrieval. The deployed demo must not depend on a live external API. Weather or DNA applications are optional only after the primary case works; they must reuse the same engine.

Acceptance: a user can load the real dataset, fit the model, inspect inferred states and reproduce preprocessing. Clearly distinguish model interpretation from verified labels.

### 9.1 Approved dataset decision (December 16, 2026)

The student approved NOAA Ann Arbor daily precipitation as the primary real-world application, replacing the market default above. Reason: broad-market index series available on FRED (S&P 500, DJIA, NASDAQ) carry vendor copyrights that prohibit redistribution, and the deployed demo must not call a live API.

- Data: NOAA NCEI GHCN-Daily station USC00200230 (ANN ARBOR U OF MICH, MI US), 2015-01-01 to 2024-12-31. It is a U.S. Government work with no redistribution restrictions. Source URL, retrieval date, checksum and preprocessing are in `data/applications/README.md`, and `scripts/fetch_weather.py` rebuilds it.
- Statistical scope is unchanged. Encode each day as wet (precipitation > threshold, default 0 mm) or dry. Fit a two-state categorical HMM with the shared EM engine. Show the series, Viterbi state segments, smoothed probabilities, estimated transition and emission matrices, and expected durations 1/(1−A_ii), including infinite durations. Label states by estimated P(wet), not by unverified weather regimes. The interpretation caveats above apply: binary encoding discards amounts, and full-sample smoothing is retrospective.
- The market pipeline is kept only as the local script `scripts/fetch_market.py`. Its data is not committed, deployed or tested, and its limitations are documented in the script.
- The endpoint is GET `/api/applications/weather` (precomputed default fit) plus POST `/api/applications/weather/fit`, in place of `/api/applications/market` in Section 10.

## 10. API and frontend contract

Implement typed request/response schemas and consistent errors. Suggested endpoints:

- GET `/api/health`
- POST `/api/simulate`
- POST `/api/inference`
- POST `/api/stability`
- POST `/api/em/fit`
- POST `/api/covariate/fit`
- POST `/api/optimization/slice`
- GET `/api/study`
- GET `/api/applications/market` (implemented as `/api/applications/weather`; see 9.1)

Use explicit limits on input lengths, iterations, upload size and likelihood-grid resolution. Return meaningful validation errors. Keep API handlers thin and statistical routines independent. Serve the frontend with SPA fallback without swallowing API errors. Use relative API URLs in production and a Vite development proxy. Expensive operations must show progress/loading state and avoid duplicate requests; do not claim background job support unless implemented.

### Request lifecycle and performance

- Use a typed TypeScript client and Pydantic schemas. Assign each run a request ID, echo it in success and error responses, and return a stable error code, actionable message and field details where applicable. Only the latest matching run may update results, errors or loading state. Retry explicitly with the same committed inputs. Never treat a browser abort as proof that server computation stopped.
- Parse CSV locally, send only validated numeric arrays to the API, and validate again on the server. Tell users that the server processes these arrays. Avoid logging raw observations or retaining uploads.
- Render the application shell independently of API readiness. Provide a retry action for startup or network failures. Keep CPU-heavy work off the async event loop, bound concurrent expensive requests, and run the Monte Carlo study offline. Show indeterminate loading unless real progress is available.
- Start conditional slices at 15 × 15, enforce a documented server-side maximum and compute only on request. Benchmark before increasing the limit. Record cold startup separately from warm end-to-end timings for preset inference, EM, covariate fits at T=100 and 500, and a default slice. Report environment, inputs and actual timings. Aim for under 1 second for warm preset inference and under 15 seconds for a standard interactive fit. Treat these as targets. Document slow cases and adjust UI defaults without changing the study protocol.

## 11. Verification

- Independently enumerate all hidden paths for T≤8; verify Forward likelihood and prefixes, Backward suffix likelihoods, smoothing marginals, Viterbi score and optimality, including time-varying transitions.
- Verify recurrence traces, tie handling, T=1, deterministic probabilities, impossible sequences, normalization, and long-sequence stability.
- Verify seeded simulation repeatability and equivalence of zero-slope covariate transitions to homogeneous inference.
- Test EM expected-count updates on small fixtures, stochastic matrices, likelihood monotonicity, label alignment, convergence and failure handling.
- Test optimizer success/failure/boundary reporting, likelihood-only equivalence, and study summaries including failed runs.
- Test CSV alignment, invalid inputs, JSON-safe serialization, API response schemas and real-data preprocessing.
- Frontend tests: canonical selection, view switching, traceback, stale responses, error/loading states. Browser smoke-test all five labs.
- From a fresh clone, install dependencies, run tests, build frontend, launch application and regenerate a small study. Verify the public URL in a fresh browser if deployed.

- Test the production build served by FastAPI, including direct navigation and refresh, static assets, health checks, structured API 404/422 responses, duplicate submissions, out-of-order success and error responses, retry after failure and responsiveness during fitting. Test that the Streamlit fallback still starts and simulates. Record commands, pass/fail counts, elapsed times and any checks that could not run.

## 12. Suggested repository structure

```text
frontend/src/{pages,components,hooks,api,types}/
backend/{main.py,routes,schemas}/
hmmlab/{simulation,inference,em,covariate,optimization,stability,diagnostics}.py
experiments/{run_monte_carlo.py,summarize.py}
data/{applications,monte_carlo}/
tests/
docs/
.github/workflows/
Dockerfile
requirements.txt
SPEC.md
README.md
AI_USAGE.md
LICENSE
```

Adapt to existing repository conventions instead of moving working files unnecessarily.

## 13. Build order and scope control

All five labs are target deliverables. Implement vertical slices and verify each before expanding. Priority is execution order, not permission to pretend unfinished features work.

1. P0: inspect existing code, preserve baseline, implement/verify shared inference engine, React/FastAPI shell and Lab 1. As soon as the preset runs through the real API, build and smoke-test the production bundle locally. Verify the Docker image binds to the configured port and serves both /api/health and the UI. Attempt an early Render deployment only after approval. Continue local work while external approval is pending.
2. P1: implement Lab 2, EM and covariate fitting. Start a small Monte Carlo pilot immediately after validating the fitter; launch the full offline study early if feasible.
3. P1: add optimization diagnostics, study results page and one real-data application using the shared engine.
4. P0 release gate: clean build, tests, documentation, public repository, deployment attempt and video. Reserve at least four hours before the deadline for verification and submission.
5. P2: additional datasets, advanced animation, extensive CI, extra model families and comprehensive agentic-coding tutorial only after release gate is secure.

If time is insufficient, prioritize a verified end-to-end application over unfinished breadth. Simplify UI before sacrificing algorithm correctness. Clearly mark partial or deferred features in README and do not expose nonfunctional controls. The existing Streamlit fallback remains usable if the new stack cannot be released.

Reserve the period from December 17, 2026, 11:30 AM ET onward for verification, fixes, recording and submission. If behind schedule, freeze new features and report unfinished items honestly.

## 14. Deliverables and definition of done

- Public GitHub repository with working source, pinned dependencies, license and README.
- README: project motivation, screenshots, architecture, installation, local run, tests, experiment reproduction, dataset provenance, limitations and deployed URL (or honest reason for no deployment).
- AI_USAGE.md: actual CLI/IDE agent workflow, important prompts, failures, corrections, human decisions and verification evidence. A tutorial is encouraged, not required. Never reconstruct fictional history.
- Public deployed application where feasible; verify access without authentication.
- 5–10 minute video: motivation, interactive inference, numerical stability, parameter learning, Monte Carlo results, real-data application, verification and actual agentic coding workflow. Demonstrate only working features and label limitations.
- Submit repository and video through the required course submission channels before the deadline.

A feature is done only when its implementation, correctness checks and user-facing workflow work together. Record actual test counts and runtime, and distinguish target scope from completed scope.

## 15. Agent workflow and handoff

- Treat this file as the project specification. Preserve user edits and inspect the working tree before changes. Keep concise persistent instructions in CLAUDE.md, milestones and dependencies in PLAN.md, and a checklist keyed to the sections above in PROGRESS.md. Update existing files in place. After each session append evidence to docs/agent-notebook.md. Keep AI_USAGE.md as a concise 1–3 page synthesis of 3–5 episodes, including a genuine wrong turn, tools and models, division of labor, verification, evidence and student reflection. Agentic development is required by the course. The report and standalone tutorial are optional. Never invent personal checks or reflection. Avoid duplicating the specification across files.
- Begin with baseline tests and a short gap assessment, then implement immediately. At each milestone run relevant checks, fix regressions, record evidence and continue to the next unblocked task. On resumption inspect the working tree and verify progress before repeating work. Do not weaken acceptance criteria to make tests pass.
- Proceed autonomously with routine local work. Obtain explicit approval before pushing, publishing, deploying externally, changing repository visibility or performing destructive operations. Do not expose secrets. Continue independent work when credentials or approval are missing.
- Before handoff, map each lab and release deliverable to verified evidence, remaining limitations and the next action. Prepare a timed 5–10 minute demonstration outline using only working features. Clearly distinguish a script from a recorded video, a deployment configuration from a verified public URL, and prepared materials from actual course submission.

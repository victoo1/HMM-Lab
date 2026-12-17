# PROGRESS.md — checklist keyed to SPEC.md

Legend: [x] implemented and verified (evidence given) · [~] implemented, verification partial · [ ] not done · [-] deferred.
All checks below were run by the agent; none are student verification.

## Baseline (2026-12-16 21:10 ET)
- [x] 36 existing tests pass (`& "$HOME/anaconda3/python.exe" -m pytest -q` → 36 passed in 6.59s)

## §4 Shared statistical contract
- [x] Forward, Backward, Smoothing, Viterbi in log space with traces — `tests/test_inference.py` (enumeration, T ≤ 8, time-varying, K=3, ties, T=1, impossible, unreachable)
- [x] Likelihood-only Forward; scan-based trace-free Forward–Backward equal to the loop
- [x] JSON-safe encoding (null + status/masks) — `tests/test_api.py::test_impossible_sequence_is_json_safe_with_status` (strict JSON parse)

## §5 Lab 1 — Model & Inference
- [x] Preset opens at t=1, state 1 in Smoothing view; filtering 0.2000 vs smoothing 0.6245 — Vitest + browser smoke
- [x] Simulation (T 1–30, seed), reveal truth labelled "simulated truth"
- [x] Linked selection: trellis click, table cell, plot click, arrow keys; persists across views — Vitest + smoke
- [x] KaTeX recurrences with actual trace values, boundary explanations
- [x] Forward/Viterbi stepping, Backward reverse stepping, progressive Viterbi traceback — Vitest + smoke
- [x] CSV upload (observation, optional covariate, optional state), local parsing/validation — `csv.test.ts`
- [x] Long-upload windowing (30-time window + slider) — unit tests + browser test with a 100-row upload (window shifts 1–30 → 2–31 on ArrowRight)
- [x] Covariate-driven inference from an upload — API test + browser test (100-row CSV with covariate); exact log transitions kept through inference, so x = 1000 gives log L = −1000, not −inf (`tests/test_covariate.py`, review finding 2)

## §6 Lab 2 — Numerical Computing
- [x] Naive vs log on same seeded data, T ≤ 5000; first underflow t = 1209 for the T=2000/5000 preset seed 615 — pytest + smoke
- [x] Impossible sequence distinguished (first true zero t = 3) — pytest
- [x] Worked LSE example

## §7 Lab 3 — Learning & Optimization
- [x] EM: expected-count update vs enumeration, monotonicity, zero-count row retention, fixed π, failure, max_iter status, reproducible starts — `tests/test_em_stability.py`
- [x] Label alignment (exhaustive ≤ 7 states, Hungarian beyond) — tested on a known permutation
- [x] EM UI: likelihood traces, iteration slider heatmaps, estimated vs true, decoded vs truth — smoke
- [x] Covariate fitter: gradient vs finite differences, zero-slope = homogeneous, boundary flags, failure reporting, constant covariate rejected, no truth in signature — `tests/test_covariate.py`
- [x] Optimization diagnostics: recorded accepted iterates/objectives per start, conditional slice (15×15 default, 31 max) — smoke
- [x] Slice invalidated by every new fit; pending slice aborted and ignored — `Learning.test.tsx` (fails without the fix) + browser smoke (review finding 1)

## §8 Lab 4 — Statistical Evaluation
- [x] CLI with reps/workers, resumable JSONL, SeedSequence(615, spawn_key) — resume verified (0 to run on rerun)
- [x] Full study committed: 400 attempted, 400 converged, 30.3 s with 8 workers; pilot (40) kept separately
- [x] Summaries with denominators, undefined when n = 0 — `tests/test_study.py`
- [x] Study page: tables, distributions with truth, diagnostics, CSV/JSON download, discussion generated from results — smoke

## §9 Lab 5 — Real-world Application
- [x] Bundled public-domain NOAA GHCN-Daily snapshot with provenance and fetch script (deviation from the market default: licensing; documented)
- [x] Precomputed default fit checked equal to a fresh fit — `tests/test_api.py`
- [x] UI: series, Viterbi regimes, smoothed/filtered probabilities, A/B/π, expected durations (∞ for absorbing), refit by range/threshold — smoke
- [~] Market pipeline: local-only `scripts/fetch_market.py` ran once (2511 returns, EM stopped at max_iter); preserved, not in the app by design; limitations documented in its docstring and README

## §10–11 API, verification, release
- [x] Structured errors, request-ID echo, limits, JSON 404 for /api, SPA fallback with refresh — pytest + curl + smoke
- [x] EM `truth` validated (shape, probabilities, row sums) before fitting; malformed truth → structured 422, never 500 — 18 parametrized cases (review finding 3)
- [x] OpenAPI: unique operation ids, no FastAPI warnings, documented 200 and error schemas checked against real responses (review finding 4)
- [x] Stale-response protection, error/retry, loading — `useRun.test.tsx`, `ModelInference.test.tsx`
- [x] Browser smoke of all five labs (1440 px) and Lab 1 at 390 px, no console errors — latest: 12 passed after the review fixes
- [x] Benchmarks: docs/performance.md (cold 2.45 s; warm preset 3 ms; full-decade weather refit 42 s documented)
- [x] Streamlit fallback starts (`/_stcore/health` 200) and its tests pass
- [x] Fresh-clone install/test/build/small study — clean venv, 132 passed, 18 Vitest passed, build OK, 8-fit study (notebook 4i). Not repeated after the review fixes (no dependency changes); latest local runs: 157 pytest, 20 Vitest
- [x] Docker image build and container smoke — in CI (Docker not installed locally); CI runs 49972811666 (e2df149) and 49975806662 (8b896e6) succeeded: python, frontend, docker jobs
- [x] Public repository pushed (https://github.com/victoo1/HMM-Lab), with student approval
- [x] Public deployment https://hmm-lab.onrender.com (Render free plan, created by the student from render.yaml); live commit 8b896e6 verified by the agent: health, routes/refresh, assets, 9 computations equal to local engine, browser smoke 13/13 at 1440 px and 390 px (notebook 6b)
- [x] Production-found phone overflow on Lab 2 fixed and guarded by a smoke check
- [ ] Student's own check of the live site, AI_USAGE personal verification and reflection, video recording, course submission — student actions

# PROGRESS.md — checklist keyed to SPEC.md

Legend: [x] implemented and verified · [~] implemented, verification partial · [ ] not done · [-] deferred

## Baseline (2026-12-16 21:10 ET)
- [x] 36 existing tests pass (`& "$HOME/anaconda3/python.exe" -m pytest -q` → 36 passed in 6.59s)

## §4 Shared statistical contract
- [x] Forward (pre-existing, enumeration-tested)
- [ ] Backward, Smoothing, Viterbi with traces
- [ ] JSON-safe encoding (null + masks)

## §5 Lab 1 — Model & Inference
- [ ] API: simulate, inference
- [ ] Trellis, linked selection, KaTeX recurrences, plots
- [ ] CSV upload with covariate, windowing for long uploads
- [ ] Backward reverse stepping, Viterbi progressive traceback

## §6 Lab 2 — Numerical Computing
- [ ] Naive vs log Forward, underflow detection, impossible vs underflow

## §7 Lab 3 — Learning & Optimization
- [ ] Baum–Welch EM, multi-start, label alignment
- [ ] Covariate HMM + L-BFGS-B fitter
- [ ] Optimization diagnostics: iterates, conditional slice

## §8 Lab 4 — Statistical Evaluation
- [ ] Monte Carlo CLI, pilot, full study, summaries, UI

## §9 Lab 5 — Real-world Application
- [ ] Dataset with provenance, preprocessing, fit, UI

## §10–11 API, verification, release
- [ ] Structured errors, request IDs, limits, SPA fallback
- [ ] Frontend tests (Vitest), browser smoke tests
- [ ] Dockerfile, CI, README, AI_USAGE

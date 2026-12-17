# PLAN.md — milestones and dependencies

Session start: 2026-12-16 21:10 ET. Feature freeze: 2026-12-17 11:30 ET. Deadline: 15:30 ET.

| # | Milestone | Depends on | SPEC § |
|---|---|---|---|
| M0 | Baseline tests, env setup (venv + portable Node), planning files | — | 13, 15 |
| M1 | Engine: Backward, Smoothing, Viterbi with traces; enumeration tests incl. time-varying, ties, T=1, impossible | M0 | 4, 11 |
| M2 | FastAPI app: health, simulate, inference; JSON-safe encoding; structured errors with request IDs; SPA serving | M1 | 10 |
| M3 | React/Vite/Tailwind shell + Lab 1 (trellis, linked selection, KaTeX recurrences, plots, CSV upload); production build served by FastAPI smoke test | M2 | 3, 5 |
| M4 | Engine + Lab 2: naive vs log Forward, underflow detection | M1 | 6 |
| M5 | Engine: EM (multi-start, label alignment); covariate model + L-BFGS-B fitter with iterate recording | M1 | 7.1, 7.2 |
| M6 | Monte Carlo CLI (SeedSequence, resumable, parallel); pilot run, then full 400-fit study in background | M5 | 8 |
| M7 | Lab 3 UI (EM + covariate + conditional slice), Lab 4 study page | M5, M6 | 7, 8 |
| M8 | Lab 5: market dataset snapshot with provenance, preprocessing script, UI | M5 | 9 |
| M9 | Dockerfile, CI workflow, README, AI_USAGE, release checks, handoff | all | 11, 14, 15 |

Risks: no Docker locally (image build unverifiable here); real-data licensing (choose a source whose terms allow redistribution, else ship a fetch script); time.

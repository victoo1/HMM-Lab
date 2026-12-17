# Demonstration video outline (target 8–9 minutes)

A script, not a recording. Every step uses features that passed the automated browser smoke test
on 2026-12-16; re-check each step yourself while rehearsing. Launch first:
`.venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000`, open http://127.0.0.1:8000.

| Time | Section | On screen | Points to make |
|---|---|---|---|
| 0:00–0:40 | Motivation | Header, five-lab navigation | HMMs: hidden states, observed symbols. One engine, five connected labs; everything computed by our own NumPy/SciPy code behind FastAPI. |
| 0:40–2:30 | Lab 1 | Preset opens at t=1, state 1, Smoothing | Filtering P(S₁=1 \| y₁=0) = 0.20 vs smoothing 0.62: later 1s change the belief about t=1. Click a node at t=3; switch to Forward: incoming candidates and LSE with real numbers. Backward: press Start, step t−1 in reverse. Viterbi: Start traceback, follow pointers. Use arrow keys to show keyboard selection. Simulate T=12, reveal truth, labelled as truth, not inference. |
| 2:30–3:30 | Lab 2 | Long scenario, Run comparison | Naive product hits exactly 0.0 at t = 1209 while the log likelihood is about −751.5. Switch to Impossible: true zero at t = 3. Do not add epsilon. LSE worked example. |
| 3:30–5:00 | Lab 3 | EM: Simulate & fit; drag iteration slider. Covariate: T=500, high; Simulate & fit; Compute slice | Likelihood rises every iteration; label alignment only after fitting. Covariate: three starts reach the same optimum; recorded iterates; conditional slice is not a profile likelihood. Optionally switch to T=100 low to show a boundary hit. |
| 5:00–6:15 | Lab 4 | Study page | 400 attempted, 400 converged, master seed 615, resumable CLI. Mean RMSE 5.01 → 2.47 (low separation, T 100 → 500) and 1.53 → 0.34 (high); boundary hits 79% at T=100 low, 0% at T=500 high. ℓ(θ̂) ≥ ℓ(θ) for every fit. |
| 6:15–7:30 | Lab 5 | Application page, year selector, matrices | NOAA public-domain data and why not a stock index (licensing). Regime with P(wet) ≈ 0.001: the state nearly follows the observation; the model mainly captures persistence (stays ≈ 2.6 and 3.2 days). Smoothing is retrospective; binary encoding loses amounts. |
| 7:30–8:15 | Verification | Terminal: `pytest -q`, `npm test`, smoke script output | Enumeration oracles, finite-difference gradient, strict JSON, 157 + 20 tests, 12/12 browser checks; optionally mention the cross-agent review (re-run before recording and quote your own numbers). |
| 8:15–9:00 | Agentic workflow | docs/agent-notebook.md, AI_USAGE.md | How tasks were specified; one wrong turn (prefix-scan speedup, or the figure caption caught in screenshot review); what you checked yourself. **Use your own words here.** |

Update (2026-12-17): the app is deployed at https://hmm-lab.onrender.com, and CI (including the
Docker build) passed. Both were verified by the agent, not yet by you. Open the live URL yourself
before recording, and show it only if it works in your browser. If the free service has been idle,
load it a minute early because the first request is slow while it restarts.

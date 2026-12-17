# HMM Lab

An interactive statistical computing laboratory for hidden Markov models, built for BIOSTAT 615
(Track A, interactive web application). Users simulate data, step through dynamic programming,
see why log-space computation matters, estimate parameters, evaluate an estimator by Monte Carlo
and apply the same code to real observations. The specification is [SPEC.md](SPEC.md).

**Live application:** https://hmm-lab.onrender.com (Render free plan, one Docker web service).
**Deployment status:** live, running commit 8b896e6 (redeployed 2026-12-17). On that build
the agent checked:
- `/api/health`, direct loads and refreshes of all five lab routes, the JSON 404 for unknown `/api` paths, and the static assets (bundle hashes identical to a local build).
- Nine representative API computations (preset inference, underflow at t = 1209, EM with label alignment, covariate fit, the extreme-covariate case, the study, the weather default fit and a refit, and a malformed-truth 422). They match the local engine up to last-digit floating-point differences (≤ 1e-9 relative).
- The browser smoke test of all five labs: 13 of 13 passed at both 1440 px and 390 px, with no horizontal page overflow and no console errors.

Later commits change documentation only. These are agent checks; the student's own check of the
live site is recorded separately in [AI_USAGE.md](AI_USAGE.md) when done.

| Lab | What it does |
|---|---|
| 1. Model & Inference | Two-state binary HMM: preset, seeded simulation or CSV upload (optional covariate). Forward, Backward, Smoothing and Viterbi on a clickable React Flow trellis; one selection links trellis, table, plots and a KaTeX recurrence with the actual trace numbers. Forward/Backward stepping, progressive Viterbi traceback. |
| 2. Numerical Computing | Naive probability-space Forward vs log-space Forward on the same seeded data (T ≤ 5000): first subnormal, first underflow, and mathematical zeros distinguished from underflow. Worked log-sum-exp example. |
| 3. Learning & Optimization | Multi-start Baum–Welch EM (likelihood traces, iteration slider over parameter heatmaps, post-hoc label alignment, decoded states). Covariate-dependent transitions fitted by L-BFGS-B with an exact gradient: true vs fitted switching curves, recorded iterates per start, boundary flags, conditional likelihood slice on request. |
| 4. Statistical Evaluation | Committed 2 × 2 Monte Carlo study (T ∈ {100, 500} × low/high emission separation, 100 replicates each, 400 fits): bias, RMSE, failure and boundary rates with denominators, distributions, diagnostics, CSV download. |
| 5. Real-world Application | Ten years (2015–2024) of daily precipitation at the University of Michigan NOAA station, encoded wet/dry and fitted with the shared EM engine: regimes, smoothed and filtered probabilities, Viterbi path, transition/emission estimates, expected durations, refits by date range and wet-day threshold. |

![Lab 1](docs/screenshots/lab1.png)

More screenshots: [Lab 2](docs/screenshots/lab2.png) · [Lab 3](docs/screenshots/lab3.png) ·
[Lab 4](docs/screenshots/lab4.png) · [Lab 5](docs/screenshots/lab5.png). They were captured by the
automated browser smoke test of the production build (`scripts/smoke_browser.py`).

## Architecture

```text
frontend/   React 19 + TypeScript + Vite + Tailwind CSS 4, React Flow (trellis), Plotly.js, KaTeX
backend/    FastAPI app: Pydantic schemas with limits, request IDs, structured errors, SPA serving
hmmlab/     Framework-independent statistical engine (NumPy/SciPy), shared by API, scripts, tests
  forward.py, inference.py   log-space Forward, Backward, Smoothing, Viterbi (+ traces)
  em.py                      Baum–Welch EM, multi-start, label alignment
  covariate.py               logistic covariate transitions, L-BFGS-B fitter, likelihood slice
  stability.py               naive vs log Forward comparison
  study.py, application.py   Monte Carlo study logic; precipitation application
experiments/ Monte Carlo CLI (resumable, parallel) and summarizer
data/        monte_carlo/{full,pilot} results; applications/ NOAA snapshot + provenance
scripts/     data retrieval, benchmark, browser smoke test
app.py       original Streamlit prototype (kept as a local fallback)
```

One production service: FastAPI serves `/api/*` and the compiled React app from the same origin.
All HMM computation runs in native Python; nothing is ported to JavaScript. CPU-heavy endpoints run
in FastAPI's threadpool with a bound on concurrent heavy requests. Every response echoes a request
ID; the frontend lets only the latest run update a page and keeps the previous result visible
(and labelled) while inputs are edited. Non-finite numbers are sent as `null` with explicit status
fields (`possible`, `filtered_defined`, `defined`), never as invalid JSON.

## Install and run locally

Requirements: Python 3.13 (3.10+ should work), Node.js 22+ (developed with 26.15).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt        # Windows: .venv\Scripts\pip ...
cd frontend && npm ci && npm run build && cd ..
.venv/bin/python -m uvicorn backend.main:app --port 8000
# open http://127.0.0.1:8000
```

Development with hot reload: run uvicorn as above, then `cd frontend && npm run dev` and open
http://127.0.0.1:5173 (Vite proxies `/api` to port 8000). API docs: http://127.0.0.1:8000/api/docs.

Docker: `docker build -t hmmlab . && docker run -p 8000:8000 hmmlab`. The image is built and
smoke-tested in CI (Docker is not installed on the development machine).
Render: `render.yaml` describes a single free Docker web service with `/api/health` as health check
and `autoDeploy: false`, so each deploy is started manually from the Render dashboard.

Streamlit fallback (the first prototype: simulation and Forward only):
`python -m streamlit run app.py`.

## Tests

```bash
python -m pytest -q                       # engine, API, study and Streamlit app tests
cd frontend && npm run typecheck && npm test
python scripts/smoke_browser.py --out /tmp/shots   # needs the server running and Chrome installed
python scripts/smoke_browser.py --base https://hmm-lab.onrender.com --width 390 --out /tmp/m
```

`pytest.ini` turns warnings into errors. Engine tests check every algorithm against exhaustive
enumeration of hidden paths (T ≤ 8, homogeneous and time-varying, K = 3, ties, T = 1, impossible
sequences), EM updates against enumerated expected counts, the covariate gradient against finite
differences, and the scan-based Forward–Backward against the sequential recursion. CI
(`.github/workflows/ci.yml`) runs Python tests, a 2-replicate study, frontend typecheck/tests/build
and a Docker build with container smoke checks (health, UI route, preset inference). See the
[Actions tab](https://github.com/victoo1/HMM-Lab/actions) for run results.

## Reproduce the Monte Carlo study

```bash
python experiments/run_monte_carlo.py --reps 100 --workers 8 --out data/monte_carlo/full
python experiments/summarize.py data/monte_carlo/full
```

Replicate r of scenario s uses `numpy.random.SeedSequence(615, spawn_key=(s, r))`, so results do
not depend on worker count or order. Re-running the same command resumes and skips finished
replicates. The committed full study (400 records, 400 converged) took 30.3 s with 8 workers;
`data/monte_carlo/pilot` holds a separate 40-fit pilot whose estimates equal the first 10 replicates
of the full study. A small reproduction: `--reps 2 --out /tmp/mc`.

## Real data: provenance

NOAA NCEI Global Historical Climatology Network – Daily, station USC00200230 (ANN ARBOR U OF MICH,
MI US), 2015-01-01 to 2024-12-31, retrieved 2026-12-16 from
https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/USC00200230.csv.
GHCN-Daily is a U.S. Government work distributed without use or redistribution restrictions;
please cite Menne et al. (2012), doi:10.7289/V5D21VHZ. Rebuild with `python scripts/fetch_weather.py`
(details and checks in [data/applications/README.md](data/applications/README.md)).

SPEC.md suggested a stock-index case. Common broad-market index series (for example S&P 500 via
FRED) carry vendor copyrights that prohibit redistribution, and the deployed demo must not call a
live API, so the bundled case uses public-domain weather data. `python scripts/fetch_market.py`
runs the same pipeline on a locally downloaded FRED series for personal exploration; that data is
gitignored and not used by the app. The weather case is the primary real-data application. The
market script is preserved but limited: its sample depends on the download date (not
reproducible from the repository), it needs network access, it is not covered by tests or CI,
and in its one recorded run (SP500, 2511 daily returns) EM stopped at max_iter without
converging. See the script's docstring for details.

## Limitations

- Render's free plan stops idle services, so the first request after a quiet period can take
  noticeably longer while the service restarts. The free instance has a small CPU allowance; at
  most two heavy computations run at once (`HMMLAB_MAX_CONCURRENT`), and further requests wait up
  to 60 s before receiving a structured 503 `busy` error.
- Lab 1 inference is for the two-state binary model; the engine and EM support general K and M,
  but the UI fits K = 2 only (the weather refit API also accepts K = 3; the UI does not expose it).
- Covariate fitting estimates only the four transition coefficients, with π and emissions fixed
  at known values, as specified.
- The weather model is a homogeneous two-state HMM on a binary encoding: it ignores rainfall
  amounts and seasonality, and smoothing is retrospective, not a forecast. One fitted regime has
  P(wet) ≈ 0.001, so the hidden state is nearly determined by each day's observation.
- A full-decade weather refit takes about 42 s ([docs/performance.md](docs/performance.md)); the
  default fit is precomputed.
- The Streamlit app is the earlier prototype and covers only simulation and Forward filtering.

## How this was built

The project was developed with AI coding agents under the student's direction; see
[AI_USAGE.md](AI_USAGE.md) and the contemporaneous log in [docs/agent-notebook.md](docs/agent-notebook.md).

License: MIT ([LICENSE](LICENSE)).

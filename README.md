# HMM Lab

[**Open HMM Lab**](https://hmm-lab.onrender.com/model) · [User guide](docs/user-guide.md) · [Build a similar app with coding agents](docs/agentic-coding-tutorial.md)

HMM Lab is a BIOSTAT 615 Track A web application for statistics students and instructors. Click a hidden state to see its calculation, learn parameters from observations, then test how often those estimates recover the truth. The same Python engine powers five interactive labs and the offline experiments.

**Reports and evidence** · [Monte Carlo results](https://hmm-lab.onrender.com/evaluation) · [Study data and summaries](data/monte_carlo/full/) · [Ann Arbor case study](https://hmm-lab.onrender.com/application) · [Data notes](data/applications/README.md) · [Performance report](docs/performance.md) · [AI workflow](AI_USAGE.md) · [Development notebook](docs/agent-notebook.md) · [CI](https://github.com/victoo1/HMM-Lab/actions)

## Try all five labs in five minutes

No installation or account is needed. Render may take a moment to wake up. Use the defaults for these examples.

1. **[Inference](https://hmm-lab.onrender.com/model)**. Load the preset. At time 1, state 1, compare filtering (0.2000) with smoothing (0.6245). Click another node, switch to **Forward** and follow the numerical substitution.
2. **[Numerics](https://hmm-lab.onrender.com/numerical)**. Choose **Long** and **Run comparison**. At step 1,209 the ordinary computation reaches zero. Repeat with **Impossible** to see a genuine zero at step 3.
3. **[Learning](https://hmm-lab.onrender.com/learning)**. Click **Simulate & fit with EM** and move the iteration slider. Compare the three starts. In **Covariate HMM**, click **Simulate & fit**, then **Compute slice**.
4. **[Evaluation](https://hmm-lab.onrender.com/evaluation)**. Compare the four rows in **Design**. All 400 fits converged, but 79 of 100 short, low-separation fits hit a parameter bound. Check **Bias and RMSE** before judging performance.
5. **[Application](https://hmm-lab.onrender.com/application)**. Switch **Year** to inspect wet and dry spells. Compare the diagonal transition probabilities with the expected stays of 2.60 and 3.24 days. Changing the year leaves the fit intact.

## What each lab computes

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

Use Git, Python 3.13 and Node.js 26 with npm to match [CI](.github/workflows/ci.yml). Run these commands from a terminal where `python` points to Python 3.13 (or use `python3.13` to create the environment on macOS/Linux).

```sh
git clone https://github.com/victoo1/HMM-Lab.git
cd HMM-Lab
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Then run from the repository root:

```sh
python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.main:app --port 8000
```

Open [the local app](http://127.0.0.1:8000/model). Use a second terminal at the repository root with the same environment activated for the checks below.

Development with hot reload: run uvicorn as above, then `npm --prefix frontend run dev` and open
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
npm --prefix frontend run typecheck
npm --prefix frontend test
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

### Release checks

The [release log](docs/agent-notebook.md) records 157 Python tests and 20 frontend tests after review. For deployed build [8b896e6](https://github.com/victoo1/HMM-Lab/commit/8b896e6), the agents checked direct routes, refreshes, API errors and nine representative computations or validation cases against local results. Browser checks passed at both 1440 px and 390 px (13/13 each). See the [health endpoint](https://hmm-lab.onrender.com/api/health) for the current service status.

## Reproduce the Monte Carlo study

Read the [saved summary](data/monte_carlo/full/summary.json) for the published results. To regenerate them, use a **new output directory**. The first two commands run a small check. The next two run the full design.

```bash
python experiments/run_monte_carlo.py --reps 2 --workers 2 --out runs/check
python experiments/summarize.py runs/check
python experiments/run_monte_carlo.py --reps 100 --workers 8 --out runs/full
python experiments/summarize.py runs/full
```

Reuse a directory only to resume the same design and seed. The runner skips existing scenario/replicate pairs, including failed attempts. Keep scratch results out of commits. The website reads the bundled study.

Replicate r of scenario s uses `numpy.random.SeedSequence(615, spawn_key=(s, r))`, so results do
not depend on worker count or order. Re-running the same command resumes and skips finished
replicates. The committed full study (400 records, 400 converged) took 30.3 s with 8 workers;
`data/monte_carlo/pilot` holds a separate 40-fit pilot whose estimates equal the first 10 replicates
of the full study.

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
  amounts and seasonality. Smoothing uses observations from the whole sequence. A wet day strongly
  favors the wet regime, but a dry day can occur in either regime. The model describes past patterns.
- A full-decade weather refit takes about 42 s ([docs/performance.md](docs/performance.md)); the
  default fit is precomputed.
- The Streamlit app is the earlier prototype and covers only simulation and Forward filtering.

## Statistical references and credits

- **Inference and decoding.** [Rabiner (1989), A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition](https://doi.org/10.1109/5.18626).
- **Parameter learning.** [Baum et al. (1970), A Maximization Technique Occurring in the Statistical Analysis of Probabilistic Functions of Markov Chains](https://doi.org/10.1214/aoms/1177697196) and [Dempster, Laird and Rubin (1977), Maximum Likelihood from Incomplete Data via the EM Algorithm](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x).
- **Bounded optimization.** [Byrd et al. (1995), A Limited Memory Algorithm for Bound Constrained Optimization](https://doi.org/10.1137/0916069).
- **Observations.** [Menne et al. (2012), GHCN-Daily, Version 3](https://doi.org/10.7289/V5D21VHZ). Station, dates and transformations are described above.

The [engine](hmmlab/) implements HMM recursions and EM directly using NumPy and SciPy. SciPy supplies numerical optimization. React Flow draws the trellis, Plotly renders statistical plots and KaTeX typesets equations. See the [Python](requirements-server.txt) and [frontend](frontend/package.json) manifests for dependencies, which retain their respective licenses.

## How this was built

The project was developed with AI coding agents under the student's direction; see
[AI_USAGE.md](AI_USAGE.md) and the contemporaneous log in [docs/agent-notebook.md](docs/agent-notebook.md).

License: MIT ([LICENSE](LICENSE)).

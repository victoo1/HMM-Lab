# How agents helped build HMM Lab

This working account covers the simulation and Forward engine, the Streamlit prototype, the architecture review, the main build session that produced the five-lab application, an independent cross-agent review and the release. The [session notebook](docs/agent-notebook.md) preserves the original prompt summaries and test reports.

## Tools, workflow and division of labor

The first two sessions identify Claude Code in VS Code and report Claude Opus 5.5 as the model. Claude Code wrote the initial Python engine, Streamlit interface, tests and accompanying documentation. Codex desktop handled repository inspection, a baseline test run, architecture review and the handoff brief. Its exact model identifier was not recorded in the session notes. No time or token percentages were measured.

The architecture was a human decision informed by an agent comparison. The student asked Codex to compare browser-side Pyodide with a Python server, then instructed it to “保留旧版架构，结合新版的优点” (keep the original architecture and incorporate the strengths of the revision). Codex kept native Python and added requirements for linked formulas, stale-response handling and early production checks. The student selected FastAPI with Render. No browser performance comparison was run. During the baseline review the default Python launcher failed and a second environment lacked pytest. Codex found the Anaconda base interpreter and ran the suite there: **36 passed in 6.14 seconds**.

Tasks were specified in writing. The [specification](SPEC.md) defines the target application and acceptance criteria. The [handoff brief](CLAUDE_PROMPT.md) tells an agent how to resume, verify and record progress. The fourth session (Claude Code in VS Code, Claude Opus 5.5, starting 2026-12-16 21:10 ET) received a pasted brief to follow both documents and work autonomously without pushing or deploying. It kept persistent instructions in [CLAUDE.md](CLAUDE.md), milestones in [PLAN.md](PLAN.md), a checklist keyed to the specification in [PROGRESS.md](PROGRESS.md), and a dated [notebook](docs/agent-notebook.md) of commands, results and wrong turns. In that session the agent wrote the remaining engine (Backward, Smoothing, Viterbi, EM, covariate fitting, stability, Monte Carlo study, real-data pipeline), the FastAPI backend, the React frontend, tests, benchmarks and these records.

Review happened at three levels. The agent ran tests and browser checks after every milestone. Codex independently audited the result (episode 5). The student made the decisions that needed a human: the architecture, approval of the weather dataset (the agent had proposed it after finding licensing problems with market data), the license holder, and the explicit approvals before publication and deployment.

## Five representative episodes

### 1. Checking a recursive algorithm independently

The first brief limited Claude Code to seeded simulation, log-space Forward and a small exhaustive test. The agent returned a general categorical model, a trace of incoming scores and a likelihood-only function. The first session reported 31 passing tests.

The most useful check was to solve the same small problem in two ways. [Forward](hmmlab/forward.py) accumulates log scores recursively. The [reference test](tests/test_forward.py) enumerates hidden paths, multiplies their probabilities and sums them by terminal state. Comparing prefixes can reveal a transition-index error even when the final likelihood looks plausible. See [commit 473e886](https://github.com/victoo1/HMM-Lab/commit/473e886).

### 2. Catching a test that could never exercise its target

The second brief asked Claude Code to preserve the displayed sequence until the next Simulate click. The [app](app.py) stores the parameters, states, observations and trace together. The [app tests](tests/test_app.py) check that changing display controls or editing pending parameters leaves the committed run intact.

The session notes describe a wrong turn. The agent initially tried to test an impossible observation through the simulator. A sequence sampled from the same model cannot exercise that case. The agent replaced the UI test with a deterministic example and kept the impossible-observation check at the engine level, where observations can be supplied directly. The deterministic UI test alone does not verify the display of impossible events. See [commit 18dab81](https://github.com/victoo1/HMM-Lab/commit/18dab81).

### 3. A speedup that did not work, and a slow case reported instead of hidden

The first covariate fits took 23–29 s at T = 500. Profiling showed `scipy.special.logsumexp` costing about 0.6 ms per call on 2 × 2 arrays; replacing it cut the fit to about 1 s with identical estimates and a test against SciPy. Real-data EM was still slow (84 s), so the agent rewrote Forward–Backward as a parallel prefix scan in the log semiring. That was a wrong turn: the scan was slower (117 s) until a further change, and even then only about 2× faster. Inspecting the likelihood trace showed the true cause: one wet-day probability drifts toward 0, where EM converges slowly. The agent kept the scan only because tests show it equals the sequential recursion. It precomputed the default fit, with a test that it matches a fresh fit, and documented the measured 42 s full refit in [docs/performance.md](docs/performance.md) instead of loosening the convergence report. Licensing drove the dataset choice: index series on FRED prohibit redistribution, so the agent proposed public-domain NOAA precipitation data and a local-only market script; the student later approved the weather dataset as the primary application ([notebook 4f](docs/agent-notebook.md), [SPEC 9.1](SPEC.md)).

### 4. Checks that could not fail, and a figure that misreported its data

Several errors were in the checks, not the code. An enumeration oracle compared Viterbi paths by exact equality and failed on two mathematically tied paths separated by one ulp. A browser test of the likelihood slice passed without computing a slice, because it waited only for a card title. A Lab 4 caption claimed boundary estimates were orange while Plotly drew every point navy. The tie and the slice test were found by reading failures and timings; the caption was found by reviewing screenshots of the production build. Each was corrected and rechecked: tolerance-based ties, waiting for the slice's own output, and separate scatter traces. The Monte Carlo discussion is now generated from the committed results instead of asserted in advance ([notebook 4b, 4h](docs/agent-notebook.md)).

### 5. An independent review by a second agent

After the build, the student ran a separate audit with Codex and pasted its findings into the Claude Code session. They are recorded in [notebook 5a](docs/agent-notebook.md). Claude Code reproduced each finding before changing code. Three were confirmed as reported. The Lab 3 likelihood slice survived a refit. Extreme covariates made a possible sequence impossible: exp(−1000) underflows to 0, so the log-likelihood became −inf instead of −1000. The OpenAPI document had duplicate operation ids and no response schemas. The fourth, EM truth validation, was broader than reported. Two malformed inputs returned 500, and nine others were silently accepted. The fixes keep exact log transitions in the model, key the slice to the fit, and validate truth before fitting. None of these bugs was caught by the existing 132 tests. For the slice, the new tests were run against the unfixed code and failed before they passed. The student reported that Codex then reviewed the fix commit (13d80d6) and independently reran the suites: 157 Python and 20 frontend tests passed. The lesson is about test design: the earlier tests checked moderate inputs and single fits, so a reviewer probing extremes and sequences of actions found what they could not.

## How correctness was checked

Every inference algorithm is compared with brute-force enumeration of hidden paths; one EM step with enumerated expected counts; the covariate gradient with finite differences; and the fast Forward–Backward with the sequential version. API responses are parsed with a JSON parser that rejects NaN. Test runs after the review fixes: 157 Python tests and 20 frontend tests passed, and the browser smoke test of all five labs passed 12 of 12 checks. After the student approved publication, GitHub Actions passed on the first run, and the agent verified the live Render deployment against the local engine. That check found that Lab 2 overflowed a 390 px phone screen. The bug was fixed, guarded by a new browser check and redeployed. These are agent-run checks; exact counts and commands are in the notebook ([6b](docs/agent-notebook.md)).

## Personal verification and reflection — pending student input

Record an actual independent check here before submission. For example, calculate the preset probability of state 0 after observing 0, compare it with the engine output, and explain what that comparison does and does not establish. Add any interaction you personally checked and its observed result.

In one or two paragraphs, describe a decision you reconsidered after reviewing agent output and what you would advise a classmate to do differently. Replace these prompts with your own account.

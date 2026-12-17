# Building an Interactive Statistical Computing Application with AI Coding Agents

*A hands-on tutorial using hidden Markov models, Claude Code and Codex*

Mingzhang Jiang · BIOSTAT 615 · Track A

[Live application](https://hmm-lab.onrender.com/model) · [User guide](user-guide.md) · [Project overview](../README.md) · [My development account](../AI_USAGE.md) · [Session notebook](agent-notebook.md)

## 1. Start with a question a student can answer

Open Lab 1 and load the preset. The first observation is zero. A student who sees only that observation should assign probability 0.2 to hidden state 1. Show the student the next four observations, all ones, and ask again. Now the answer is about 0.625. How could an application let someone discover why the answer changed?

That question gives you a small application to build. You will create a numerical calculation, check it against all possible hidden paths, and expose enough intermediate results for a reader to follow the change. Then you will see how the same development process extends to fitting, simulation studies and deployment.

You should be comfortable reading Python functions and conditional probabilities. You can complete the first calculation with the Python standard library. The later exercises use the HMM Lab repository as a working reference. You can stop after the first interactive page and still have a useful teaching tool.

**How to use this tutorial.** Work through [setup](#2-prepare-a-workspace), [the brief](#3-write-a-brief-with-acceptance-tests), [implementation](#4-build-one-calculation) and [independent checks](#5-check-the-answer-by-enumeration) in order. Then try [the interface](#6-connect-a-calculation-to-a-screen), [experiments](#7-run-a-reproducible-experiment), [review](#8-ask-for-an-independent-review), [release](#9-test-the-release) and [a transfer exercise](#10-apply-the-workflow-to-a-new-problem). The appendices give reusable prompts, a checklist and a troubleshooting table.

I used Claude Code for most implementation and Codex for design comparisons and independent review. You can use one coding agent in separate sessions. The prompts below are teaching examples adapted for this exercise. The [original handoff](../CLAUDE_PROMPT.md) and [development notebook](agent-notebook.md) document the actual project. Keep your own record of what you asked, what changed and which results you checked yourself.

## 2. Prepare a workspace

Keep a working reference and a separate place for your own experiments. Install Git and Python 3.13. Add Node.js 26 with npm if you want to build the React interface. These versions match the [project workflow](../.github/workflows/ci.yml). Choose an agent that can read files, edit code and run tests in a workspace. Open the folder in your editor and sign in through your chosen tool.

Start in a directory where you can create a new checkout. If you already have one, check for uncommitted work before experimenting.

```sh
git clone https://github.com/victoo1/HMM-Lab.git
cd HMM-Lab
git status --short
python -m venv .venv
```

If needed, substitute `python3.13` for `python` in the last command. Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in Bash. Install the reference dependencies and run a baseline.

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests/test_forward.py tests/test_inference.py
git switch -c practice/hmm
mkdir practice
```

Keep the terminal at the repository root. Save your small application in `practice`. Run the Python examples below as separate scripts saved at the repository root, or paste each complete block into a fresh Python session there. Imports of `hmmlab` rely on that working directory. Leave the reference implementation and its tests unchanged during the first exercises.

Give the agent this first task in the project workspace.

> Read the README and identify the entry points for inference, tests and the browser. Report the current branch and any existing changes. Run the two baseline test files using the project environment. Make no edits. Tell me which command you ran and what failed, if anything.

Compare its answer with the test output you saw. Check the interpreter path if results differ. An editor may launch its own terminal outside the activated environment. Resolve baseline failures before attributing them to new work.

Create `practice/notes.md`. Give each entry a date, a goal, the agent and model if known, a command, an observed result and one unresolved question. Record the first failure while its details are still visible. Keep private prompts, credentials and identifying data out of public examples.

## 3. Write a brief with acceptance tests

“Build an HMM visualizer” leaves the agent to choose what a node means. A plausible implementation might display the probability of a state after seeing the entire sequence while labeling it as a prediction based on the past. Both quantities lie between zero and one. A good-looking chart would give little warning.

Write `practice/brief.md` before asking for code. Put the following decisions in it.

| Decision | Specification for the exercise |
|---|---|
| Audience | A student who knows Bayes’ rule and is learning dynamic programming |
| Inputs | Five observations, `0 1 1 1 1`, and two hidden states numbered 0 and 1 |
| Initial state | Each state starts with probability 0.5 |
| Transition matrix A | Each row gives probabilities of the next state. Staying has probability 0.9. |
| Emission matrix B | Rows are states, columns are observed symbols. The probabilities of a one are 0.2 and 0.8. |
| Output | Select a time and state. Show the joint probability, filtered probability and smoothed probability with distinct labels. |
| Acceptance | At time 1, state 1, filtering gives 0.2 and smoothing gives about 0.6245. At time 5 they agree. |
| Limit | No parameter estimation, file upload or deployment in this milestone |

Now ask the agent to propose a plan.

> Read practice/brief.md. Write down the shapes of each array, what information each output conditions on, and how the time labels map to Python indices. Give me three checks that could catch a wrong answer. Stop before implementing.

Read its plan with a pencil. If Python index zero corresponds to the first observation, the first transition takes you to index one. A length-one sequence needs no transition. This simple observation will catch several indexing mistakes later.

For a longer project, separate stable decisions from current progress. HMM Lab uses a [specification](../SPEC.md) for scope, [agent instructions](../CLAUDE.md) for working conventions, a [plan](../PLAN.md) for sequencing and a [progress record](../PROGRESS.md) for handoffs. For a small exercise, the brief and your notes are enough. Add another file when it answers a question your next session would otherwise have to reconstruct.

## 4. Build one calculation

Work out the first two columns yourself. At the first observation, the joint masses for states 0 and 1 are 0.5 × 0.8 = 0.4 and 0.5 × 0.2 = 0.1. Their sum is the probability of observing zero. Dividing the second mass by that sum gives 0.2.

At the next time, the joint mass reaching state 1 before emission is 0.4 × 0.1 + 0.1 × 0.9 = 0.13. Multiply by 0.8 for the observed one to get 0.104. Ask the agent for the smallest function that exposes those intermediate quantities.

> Implement practice/engine.py with a pure forward(pi, A, B, y) function. Return every row of joint probabilities. Use ordinary arithmetic for this short example. Add a test for the first row, the second mass in state 1 and a length-one sequence. Keep the interface out of the engine. Run only the new tests and show the diff.

Here is a reference you can run independently. Compare the agent's output before showing it this version. The example assumes valid inputs and deliberately uses ordinary floating-point probabilities.

```python
from math import isclose, log

def forward(pi, A, B, y):
    rows = [[p * B[j][y[0]] for j, p in enumerate(pi)]]
    for symbol in y[1:]:
        previous = rows[-1]
        rows.append([
            B[j][symbol] * sum(mass * A[i][j]
                               for i, mass in enumerate(previous))
            for j in range(len(pi))
        ])
    return rows

pi = (0.5, 0.5)
A = ((0.9, 0.1), (0.1, 0.9))
B = ((0.8, 0.2), (0.2, 0.8))
rows = forward(pi, A, B, [0, 1, 1, 1, 1])
assert isclose(rows[1][1], 0.104)
print(rows[0], log(sum(rows[-1])))
```

Expect `[0.4, 0.1]` and approximately `-3.098811`. Inspect the code for accidental reuse of the current row while it is still being computed. Both destination states must read the same previous row.

Next ask for a backward pass. Define the terminal row as ones. For each earlier state, sum over possible next states, multiplying the transition probability, the next observation's emission probability and the next backward value. At each time normalize the elementwise product of forward and backward rows to obtain smoothing. Filtering normalizes the forward row alone.

Ask for a separate Viterbi function if you need a single most likely path. Replace the incoming sum by a maximum, record which previous state won for each destination, and trace back from the best terminal state. Choosing the larger smoothed probability independently at each time answers a different question.

For longer sequences, ask for a log-space implementation in a second pass. Multiplication becomes addition. To add probabilities, subtract the largest log term before exponentiating, sum, take the log and add the largest term back. Handle the all-negative-infinity case explicitly. Compare short sequences against your first function, then try the long and impossible examples in [Lab 2](https://hmm-lab.onrender.com/numerical). Inspect [the production implementation](../hmmlab/forward.py) after your own tests run.

## 5. Check the answer by enumeration

Two implementations that share a helper can share its mistake. For five observations and two states, you can afford a completely different approach. List all 32 hidden paths. Multiply the factors along each path and add the resulting weights. To find the posterior probability of starting in state 1, sum just the weights for paths beginning in 1 and divide by the total.

Run this block against the installed checkout. The path weights use explicit numbers from the brief. The reference calculation never calls the engine's transition or emission helpers.

```python
from itertools import product
from math import isclose, log, prod
from hmmlab import PRESET_MODEL, PRESET_OBS
from hmmlab.inference import infer_all

y = (0, 1, 1, 1, 1)
assert tuple(PRESET_OBS) == y

def weight(path):
    transitions = prod(0.9 if a == b else 0.1
                       for a, b in zip(path, path[1:]))
    emissions = prod(0.8 if s == obs else 0.2
                     for s, obs in zip(path, y))
    return 0.5 * transitions * emissions

weights = {p: weight(p) for p in product((0, 1), repeat=len(y))}
total = sum(weights.values())
best = max(weights, key=weights.get)
result = infer_all(PRESET_MODEL, PRESET_OBS)
assert isclose(result["forward"].loglik, log(total), abs_tol=1e-12)
assert tuple(result["viterbi"].path) == best
for t in range(len(y)):
    expected = sum(w for p, w in weights.items() if p[t] == 1) / total
    assert isclose(result["smoothing"].smoothed[t, 1], expected,
                   rel_tol=0, abs_tol=1e-12)
print(len(weights), log(total), best, result["smoothing"].smoothed[0, 1])
```

Expect 32 paths, log likelihood −3.098811, five ones and a first smoothed probability near 0.624502. Replace the engine call with your practice functions and adapt the assertions to your return values. Retain the independent path weights. Then deliberately change one transition in your practice implementation and confirm that a test fails. Restore the original line.

The symmetric preset has a blind spot. Transposing its transition matrix changes nothing. Try a second model with switching probabilities 0.05 and 0.30, and encode those probabilities separately in the enumerator. Shorten the sequence to one observation and verify that changing either switching probability has no effect. For ties, compare optimal scores unless you have specified how ties are broken.

One early HMM Lab test tried to simulate an impossible observation from the very model that excluded it. That event had probability zero, so no choice of seed could produce it. The useful fix was to feed a contradictory observation directly into inference and test the simulator with a deterministic allowed sequence. Ask yourself whether each test can actually reach the branch it claims to cover. See [Forward tests](../tests/test_forward.py) and [inference tests](../tests/test_inference.py).

## 6. Connect a calculation to a screen

Give your agent a narrow interaction to implement.

> Create practice/app.py with Streamlit. Import the functions in engine.py. Display the five observations, a time selector and a state selector. For the selected cell show the joint mass, filtered probability, smoothed probability and the numbers used to compute them. Read the values from the returned arrays. Add a test that changes the time selector. Keep this page local.

Start the practice page with `python -m streamlit run practice/app.py`. Check the first and final columns. Click around in an unusual order. Select time 5, state 0, then time 1, state 1. The values should return to your hand calculation. Ask a classmate to explain why the two probabilities coincide at the final time. If the page gives no clue, add the observations used by each calculation to its label.

HMM Lab began with a [Streamlit prototype](../app.py). A shared Python engine made it possible to add React and FastAPI later. To see the larger version locally, run these commands from the root. Stop the local server with Ctrl+C when finished.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
python -m uvicorn backend.main:app --port 8000
```

Open [the local model page](http://127.0.0.1:8000/model). Select a node, change an input in simulation mode and wait before running. Which parameters explain the visible output? Keep editable inputs separate from the inputs associated with a completed result. Store a selection as a time and state so the trellis, table and formula can all look up the same trace.

For a second exercise, ask the agent to display an impossible sequence. JSON cannot represent negative infinity as an ordinary number. Inspect [the API](../backend/main.py) for the distinction between a missing numeric value and the flag explaining it. Verify that your interface never converts an undefined conditional probability into a plausible zero.

## 7. Run a reproducible experiment

Once the page works, decide what claim you want to test. HMM Lab asks how sequence length and emission separation affect recovery of four transition coefficients. For each switching direction the log odds are an intercept plus a slope times a covariate. The experiment fixes the initial distribution and emissions. This keeps the question focused on transition estimation.

Before launching hundreds of fits, ask the agent to justify one. For Baum–Welch, compare the expected counts for one update against path enumeration. For the covariate model, compare each analytic derivative with a central difference of the objective at an interior point. Try more than one step size. These checks target different estimators. See [EM tests](../tests/test_em_stability.py) and [gradient tests](../tests/test_covariate.py).

Run a small version of the published design in a fresh directory.

```sh
python experiments/run_monte_carlo.py --reps 2 --workers 2 --out runs/tutorial
python experiments/summarize.py runs/tutorial
```

Look for eight records across four scenarios. Run the first command again. It should find eight completed records and schedule zero new ones. Each scenario and replicate has its own deterministic random stream. If you change the design or seed, choose another output directory. The resume logic recognizes existing identifiers, including failed attempts.

Two replicates check the machinery. Use the full bundled study to answer the statistical question. Recalculate one diagnostic without calling the summarizer.

```python
import csv
from collections import Counter

with open("data/monte_carlo/full/records.csv", newline="") as f:
    rows = list(csv.DictReader(f))
assert len({(r["scenario"], r["replicate"]) for r in rows}) == len(rows) == 400
hits = Counter(r["scenario"] for r in rows if r["boundary"] == "True")
print(Counter(r["status"] for r in rows))
for name in ("T100_low", "T100_high", "T500_low", "T500_high"):
    print(name, hits[name])
print(f"{sum(hits.values()) / len(rows):.2%}")
```

All 400 fits converged. Boundary counts are 79, 8, 18 and 0, or 26.25% overall. At length 100, improving separation reduces the count from 79 to 8. The optimizer can satisfy its stopping rule while an estimate lies at the imposed limit. Ask your agent to report both outcomes and retain the individual fit records.

For longer runs, keep one process responsible for writing results. While it runs, draft the interpretation and check the plotting code on pilot data. Leave numerical conclusions blank until the final output exists. Record worker count, seed, runtime and stopping rules in your notebook.

### Move from simulation to recorded observations

Simulation gives you a true state sequence for comparison. The [Ann Arbor application](https://hmm-lab.onrender.com/application) gives you daily measurements and no independent labels for the hidden weather regimes. Change your verification strategy accordingly. Start with the transformation you can check directly.

Read the [data notes](../data/applications/README.md). Before looking at the fitted model, predict how a trace of precipitation should be classified under the rule “strictly greater than zero millimeters.” Then inspect the bundled file.

```python
import csv
from datetime import date, timedelta

with open("data/applications/ann_arbor_precip.csv", newline="") as f:
    days = list(csv.DictReader(f))
assert len(days) == 3653
for i, row in enumerate(days):
    assert date.fromisoformat(row["date"]) == date(2015, 1, 1) + timedelta(days=i)
    assert float(row["prcp_mm"]) >= 0
traces = [row for row in days if row["mflag"] == "T"]
assert len(traces) == 507
assert all(float(row["prcp_mm"]) == 0 for row in traces)
for threshold in (0, 1):
    print(threshold, sum(float(row["prcp_mm"]) > threshold for row in days))
```

The date check matters because two adjacent rows represent a one-day transition. Silently dropping a missing day would let a two-day interval masquerade as a single step. All 507 traces count as dry under this encoding. Ask your agent to explain this convention in the interface and to keep the original measurements available for sensitivity checks.

Now select a single year in the application. Distinguish changing the plot window from fitting the model to a shorter sequence. If you change the threshold as well as the date range, you cannot attribute a difference to either change alone. Write down a pair of runs that isolates one choice.

Finally, ask what the fitted parameters mean. An estimated probability of staying in the wet state of 0.6913 implies an average stay of about 3.24 days under the model. That calculation checks the interpretation of the displayed number. It does not establish that an unobserved regime really persisted for three days on any particular occasion.

## 8. Ask for an independent review

Give a fresh agent the brief and working tree. Withhold the implementing agent's conclusions until the reviewer has tried its own examples.

> Review this project without editing it. Find a statistical edge case, a sequence of user actions that could show stale results, and an invalid API input. For each confirmed problem give the smallest reproduction, expected behavior, observed behavior and a proposed regression test. Separate suspicions from demonstrated failures.

HMM Lab already had 132 passing Python tests and 18 passing frontend tests when review exposed several defects. Here are three exercises derived from [the fixes](https://github.com/victoo1/HMM-Lab/commit/13d80d6).

**A tiny transition.** Force the first state to be zero and use deterministic emissions. Observations zero and one then demand exactly one switch. Give that switch log odds of −1000. Run this local API test without starting a server.

```python
from fastapi.testclient import TestClient
from backend.main import app

payload = {
    "params": {"p_init1": 0.0, "emit1_s0": 0.0, "emit1_s1": 1.0,
               "switch01": 0.1, "switch10": 0.1},
    "obs": [0, 1],
    "covariate": {"x": [1000.0, 0.0], "theta": [0.0, -1.0, 0.0, 0.0]}
}
with TestClient(app) as client:
    response = client.post("/api/inference", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["possible"] and body["loglik"] == -1000.0
    assert body["viterbi"]["path"] == [0, 1]
    print(body["loglik"], body["viterbi"]["path"])
```

The earlier inference code converted a log probability to ordinary probability and back. The intermediate value rounded to zero. Keeping the log transition directly preserves the finite answer. Adding a small constant to every probability would also change genuinely forbidden paths. Keep the impossible example as a companion test.

**An outdated plot.** In Lab 3 compute a likelihood slice, change the seed and fit again. The old surface should disappear. Repeat while the first slice is loading. A delayed response must never attach itself to the new fit. Read the [interaction tests](../frontend/src/pages/Learning.test.tsx) to see how a controlled delay makes the second case repeatable.

**Malformed truth.** Supply a transition row whose entries sum to more than one in a local EM test. Expect a structured 422 response identifying the field. The original implementation silently accepted some malformed inputs and raised server errors on others. Compare the [API tests](../tests/test_api.py) with the checks performed inside the statistical engine.

Ask the implementing agent to reproduce each issue before changing code. For the stale plot, both new tests failed when the fix was temporarily removed. That evidence tells you what the tests protect.

## 9. Test the release

Run the checks from the repository root and inspect any skipped tests. Repeat the installation in a clean checkout before sharing your own application.

```sh
python -m pytest -q
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
```

Start the server as in chapter 6. With Chrome installed, use a second activated terminal for the browser checks.

```sh
python scripts/smoke_browser.py --base http://127.0.0.1:8000 --width 1440 --out runs/desktop
python scripts/smoke_browser.py --base http://127.0.0.1:8000 --width 390 --out runs/phone
```

The first deployed numerical page occupied 454 pixels on a 390-pixel screen. Earlier checks had confirmed that the page loaded. They never measured its width. The [mobile fix](https://github.com/victoo1/HMM-Lab/commit/8b896e6) let the layout shrink and wide equations scroll inside their own containers. The browser test now checks the width of every page.

For the full application, inspect the [Dockerfile](../Dockerfile) and [Render configuration](../render.yaml). Build the image with `docker build -t hmmlab .` and run `docker run -p 8000:8000 hmmlab` after stopping the local server. Check `/api/health`, refresh `/model` directly and repeat the preset. A healthy API alone cannot tell you whether the compiled interface was included.

To publish your own version, review the files and data rights, push to a repository you control, and connect that repository to a Docker web service using the configuration above. Confirm the service settings and costs before creating it. This project uses manual deployments. Record the deployed commit and test the public URL in a fresh browser. Check the first visit after an idle period separately from warm requests.

## 10. Apply the workflow to a new problem

Try building a bootstrap teaching page. Give students the sample `[0, 1]` and ask them to predict the distribution of the mean after drawing twice with replacement. The four equally likely ordered samples give means 0, 0.5, 0.5 and 1. You now have an exact check before writing any simulation code.

Ask the agent for a seeded simulator and a page showing each draw. Test that repeated indices are possible. Compare the simulated frequencies with 0.25, 0.50 and 0.25 using a tolerance justified by the number of repetitions. Change the sample while a run is pending. Check that the results stay associated with the right input.

Finish with a short explanation of what you personally verified, where the agent went wrong and which uncertainty remains. Link the test or commit that captures the correction. A reader should be able to repeat your most important check without reading your conversation history.

## Appendix A. Reusable prompts

Replace the bracketed text with one concrete decision. Use one prompt at a time.

1. **Scope** — “Read [brief]. List ambiguous statistical conventions before editing.”
2. **Baseline** — “Run [tests] and record existing failures separately.”
3. **Engine** — “Implement [function] with intermediate values. Keep display formatting outside it.”
4. **Reference** — “Check [tiny case] independently without importing production helpers.”
5. **Interface** — “Trace [cell] from the displayed value back to the calculation.”
6. **Experiment** — “Run [pilot] in a new directory and verify restart behavior.”
7. **Review** — “Try to disprove [claim]. Give a runnable counterexample if possible.”
8. **Regression** — “Show [test] failing before the fix and passing afterward.”
9. **Release** — “Compare [public result] with the same local inputs. Report discrepancies.”
10. **Handoff** — “Record changed files, commands, failures and the next unchecked claim.”

## Appendix B. Verification checklist

- [ ] I can calculate one output independently.
- [ ] A deliberately wrong implementation fails a relevant test.
- [ ] Impossible events and numerical underflow produce distinguishable results.
- [ ] Repeated runs and delayed responses leave the correct data on screen.
- [ ] I can reproduce a reported percentage from individual records.
- [ ] A clean environment can follow the installation instructions.
- [ ] The public page works after refresh and at phone width.
- [ ] My report distinguishes my checks from the agent's checks.

## Appendix C. When a check fails

| Symptom | First diagnostic |
|---|---|
| First column correct, second wrong | Inspect transition direction and emission time. |
| Filtering and smoothing always match | Check the terminal row and the direction of the backward loop. |
| Similar likelihood, reversed state names | Permute labels consistently before comparing estimates. |
| New experiment finishes instantly | Inspect existing replicate identifiers and the output directory. |
| Old plot appears after refitting | Control request completion order in an interaction test. |
| Local build works, public route fails | Compare deployed revision, static files and direct route handling. |

For additional examples of decisions made during development, see the [session notebook](agent-notebook.md) and [performance measurements](performance.md).

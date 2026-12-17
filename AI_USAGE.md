# How I built HMM Lab with coding agents

I wanted students to be able to click a node in a hidden Markov model and see exactly where its probability came from. That idea shaped how I worked with coding agents throughout HMM Lab. I asked for the intermediate calculations behind each result so that I could compare what the application showed with what the algorithms actually computed.

## Tools, workflow and division of labor

I used Claude Code in VS Code for most of the implementation. My [session notebook](docs/agent-notebook.md) identifies the model as Claude Opus 5.5. Claude Code wrote the Python engine, the Streamlit prototype, the FastAPI backend, the React interface, the experiments and most of the tests. I used Codex desktop to compare architectures, refine the project brief, review the implementation independently and check the deployed application. I also used it to help draft and edit this report. I did not record the exact Codex model or track hours by tool.

I made the main design and release decisions. After asking Codex to compare running Python in the browser with using a server, I chose FastAPI and Render so we could reuse the existing Python environment. I also approved switching the main application from market returns to Ann Arbor precipitation. We could bundle the NOAA observations with the project, which made the example easier to reproduce. I set up the Render service and redeployed it after a mobile layout fix.

I started with small requests, then used a written [specification](SPEC.md) and [handoff brief](CLAUDE_PROMPT.md) for longer sessions. I asked Claude Code to test each milestone, record failures and keep working on independent tasks while experiments ran. It maintained [project instructions](CLAUDE.md), a [plan](PLAN.md) and a [progress checklist](PROGRESS.md). These files gave me a way to see what had been verified and where the next session should resume.

## Five representative episodes

### 1. Checking Forward by counting paths

My first request covered seeded simulation, the Forward algorithm in log space and a small example that could be checked exhaustively. Claude Code produced a [Forward implementation](hmmlab/forward.py) that records the incoming scores for each state. It also wrote a [reference test](tests/test_forward.py) that lists every possible hidden path and sums its probability in ordinary probability space.

For five binary observations, there are only 32 paths. Comparing results at each prefix gives a way to catch a transition applied one step too early, even if the final likelihood looks plausible. The first [implementation commit](https://github.com/victoo1/HMM-Lab/commit/473e886) includes both approaches.

### 2. A test that could never reach its target

I asked Claude Code to keep the simulated sequence fixed while I changed display settings. While testing the [Streamlit app](app.py), it also tried to check how the interface displayed an impossible observation. The simulator was generating data from the same model used for inference, so it could never produce the event the test needed.

Claude Code changed the [interface test](tests/test_app.py) to use a deterministic model and tested impossible observations by supplying them directly to the engine. The [revised test](https://github.com/victoo1/HMM-Lab/commit/18dab81) confirmed that the interface handled deterministic data. It still could not tell us how the interface would display an impossible sequence.

### 3. An optimization that made the fit slower

Fitting the weather model took 84 seconds in an early run. Claude Code tried a parallel prefix scan for Forward–Backward. The next run took 117 seconds. Profiling showed that combining batches of log probabilities was expensive. A revised implementation helped, but one emission probability still approached zero slowly over hundreds of EM iterations.

We kept a precomputed default fit and added a test comparing it with a fresh fit. The [performance report](docs/performance.md) records about 42 seconds for a full refit on the development machine. Users can explore the results immediately and rerun the fit if they choose.

### 4. A passing browser test and a misleading caption

I wanted users to inspect a two-dimensional likelihood slice. Claude Code discovered that its browser test could pass before computing anything because it waited for the card title. It changed the test to wait for the computed grid. Reviewing screenshots also exposed a caption that described boundary estimates as orange even though every point was navy. Claude Code separated the plotted groups and checked the revised figure. Both corrections are in the [development notes](docs/agent-notebook.md).

### 5. Asking a second agent to challenge the implementation

After 132 Python tests and 18 frontend tests passed, I asked Codex to audit the project against the specification. It found that a new fit could inherit the previous fit’s likelihood surface. It also found a sequence whose log-likelihood should have been −1000. Converting a log transition probability of −1000 back to ordinary probability rounded it to zero, so the app called the sequence impossible.

I passed the findings to Claude Code. It reproduced both problems, tied each surface to its own fit and preserved log transition probabilities throughout inference. It temporarily removed the surface fix to confirm the new tests failed without it. Codex then reviewed the [fixes](https://github.com/victoo1/HMM-Lab/commit/13d80d6) and independently reran the suites. All 157 Python tests and 20 frontend tests passed.

## Verification

I asked for checks that used a different calculation from the one being tested. Along with path enumeration, the agents checked one EM update against enumerated expected counts and compared the optimizer’s analytic gradient with finite differences. The gradient check was especially useful because an optimizer can report convergence even when it has been given an incorrect derivative.

I also checked the overall boundary rate against the four counts in [Lab 4](https://hmm-lab.onrender.com/evaluation). Codex did the arithmetic, and I confirmed that 79, 8, 18 and 0 added up to 105 of 400 converged fits, or 26.25%. Of those 105 cases, 79 came from short sequences with poorly separated emissions. All 100 fits in that group converged, yet most reached a parameter bound.

## Reflection

I’d tell a classmate to write down one small example with a known answer before asking an agent to build a statistical tool. For an HMM, I’d start with a sequence short enough to list every hidden path. That gives you something concrete to question when the output looks convincing.

I’d also give a second agent a specific review task. In this project, changing the seed and fitting twice exposed a problem that a single successful fit missed. Next time I’d include sequences of user actions like that in my original brief.

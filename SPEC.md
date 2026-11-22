# HMM Lab

**To the coding agent** — Build a Track A interactive statistical computing app for BIOSTAT 615. Its primary experience is stepping through an HMM and seeing how the same selected time and state determine the highlighted trellis node or table cell, the plot marker, and the worked calculation.

## Milestones

| Milestone | Deadline (ET) | Required result |
| --- | --- | --- |
| Checkpoint | November 23, 2026, 11:59 p.m. | Working two-state binary HMM simulator and four inference views, including clickable Forward and Viterbi trellises, an example, and correctness tests. Submit the course checkpoint report. |
| Final | December 17, 2026, 3:30 p.m. | All checkpoint features, covariate-dependent simulation and fitting, a reproducible \(2\times2\) parameter recovery study and interactive results page, public GitHub repository, public Streamlit deployment, and 5–10 minute demo video. |

Use Python, Streamlit, Plotly, NumPy, SciPy, and pytest. Implement simulation and the dynamic programming routines directly. Use SciPy for numerical primitives and optimization. Keep the statistical routines independent of Streamlit.

## Checkpoint user workflow

1. Open the app with a ready-to-explore short example or configure and simulate a model. Use two hidden states and symbols 0 and 1. Expose the initial probability of state 1, the probability of switching from each state, and the probability of observing 1 in each state. Derive complementary probabilities. Accept a seed and an integer sequence length. Start with lengths 1–30 and default to 12 so the trellis stays readable.
2. On simulation or preset load, commit the model and data together. Show observations and, for simulations, the generated hidden states as an optional reveal. Treat model edits as pending until simulation is requested. Reuse the current sequence and computed inference results when changing views.
3. Choose Forward, Backward, Smoothing, or Viterbi. Keep one shared selected pair \((t,j)\) across algorithms. Use a time slider and state selector as keyboard-accessible controls. Click a Forward or Viterbi node to update both controls, the plot marker, and the explanation. Backward's step-in-computation-order control moves from \(T\) toward 1. Viterbi has a separate traceback mode that starts at the winning terminal state and follows the stored pointers one step at a time.
4. In Forward, highlight the two incoming edges at the selected node and show their scores and log-sum-exp. In Viterbi, show the same candidates with the winning edge emphasized and display its pointer. At \(t=1\), explain initialization and omit incoming edges. Use Backward and Smoothing tables that highlight the selected cell and show the terms for that cell. All explanations must use trace values produced by the algorithm. Retain the current selection when switching among the four recurrence views. Keep traceback progress separate from the shared selection so users can return to their comparison.
5. Show a linked evolution plot. Forward plots filtered state probabilities, and Smoothing plots smoothed state probabilities. Backward plots log suffix likelihoods and Viterbi plots log best-prefix scores, with explicit axis labels. Mark the selected time and state. Viterbi traceback reveals the decoded path progressively. Render impossible scores as \(-\infty\) in explanatory text and as gaps in charts.

**Example preset.** Use initial distribution \((0.5,0.5)\), switch probabilities \((0.1,0.1)\), emission probabilities \(P(Y=1\mid S=0)=0.2\), \(P(Y=1\mid S=1)=0.8\), and observations \((0,1,1,1,1)\). Open at \(t=1\), state 1, to show how later observations change the state probability when switching from Forward to Smoothing. The preset has no supplied ground-truth states.

## Statistical contract

Use time labels \(1,\ldots,T\) in the UI and zero-based array offsets in Python. Use \(A_t[i,j]=P(S_{t+1}=j\mid S_t=i)\) for the outgoing transition at time \(t\). A homogeneous model uses the same \(A\) at every transition. Internally accept a homogeneous \(K\times K\) matrix or a time-varying \((T-1)\times K\times K\) array. The UI uses \(K=2\). Accept a \(K\times M\) emission matrix internally and use \(M=2\) in the UI. Validate shapes, indices, finite probabilities and row sums. Support probabilities at 0 and 1, including deterministic models.

Let \(e_t(j)=\log P(Y_t=y_t\mid S_t=j)\). Compute in natural-log space with \(\log 0=-\infty\).

- **Forward.** Initialize \(a_1(j)=\log \pi_j+e_1(j)\). For \(t>1\), use \(a_t(j)=e_t(j)+\operatorname{LSE}_i[a_{t-1}(i)+\log A_{t-1}[i,j]]\). The log likelihood is \(\ell=\operatorname{LSE}_j a_T(j)\). Filtering probabilities come from normalizing the current Forward row when its normalizer is finite.
- **Backward.** Initialize \(b_T(i)=0\). Use \(b_t(i)=\operatorname{LSE}_j[\log A_t[i,j]+e_{t+1}(j)+b_{t+1}(j)]\). This score uses only observations strictly after \(t\), conditional on the state at \(t\).
- **Smoothing.** Normalize \(a_t(j)+b_t(j)\) across states and exponentiate to obtain \(P(S_t=j\mid y_{1:T})\).
- **Viterbi.** Initialize as in Forward. Replace log-sum-exp by max and store the winning predecessor for each reachable node. Break ties by choosing the lowest index among maximizing states, including the terminal choice. Trace backward from the winning terminal state. An unreachable node has no pointer. Label scores as best joint prefix log scores, and the decoded sequence as the most likely joint path.

A zero-likelihood sequence has no smoothing probabilities or decoded path. A zero-likelihood prefix has no filtering probabilities. Explain these cases without dividing by zero or emitting NaNs. Handle \(T=1\) using the boundary formulas and an empty set of transitions.

## Final covariate model and live fitting

Use one covariate \(x_t\) per outgoing transition, drawn independently from a standard normal in simulations. With coefficients ordered as \((\alpha_{01},\beta_{01},\alpha_{10},\beta_{10})\), define

\[
q_{01,t}=\operatorname{logistic}(\alpha_{01}+\beta_{01}x_t),\qquad
q_{10,t}=\operatorname{logistic}(\alpha_{10}+\beta_{10}x_t),\qquad
A_t=\begin{pmatrix}1-q_{01,t}&q_{01,t}\\q_{10,t}&1-q_{10,t}\end{pmatrix}.
\]

Generate \(S_1\) from \(\pi\), emit \(Y_1\), and then draw each next state from the current state's row of \(A_t\) before emitting its observation. Use the same covariate indexing for simulation, inference and fitting. Compute transition log probabilities from logits with stable log-sigmoid and log-complement formulas.

Provide one live fit page. Let users choose high or low emission separation, length 100 or 500, and a seed. On an explicit button click, simulate and fit once. Plot the two true and fitted switching curves against the covariate, compare all four coefficient estimates with truth, and display the final log likelihood and optimization status. Keep truth and simulated states out of the fitting function. Fix emissions and \(\pi\) at the preset values during estimation. Preserve results across display-only interactions.

**Implementation defaults.** Use truth \((-1.0,0.8,-0.8,-0.6)\), \(\pi=(0.5,0.5)\), and binary emissions \(P(Y=1\mid S=0,1)=(0.15,0.85)\) for high separation and \((0.35,0.65)\) for low separation. Share these presets with the offline study.

Minimize negative Forward log likelihood with SciPy L-BFGS-B. Use coefficient bounds \([-8,8]\) and label the result as bounded maximum likelihood. Use three deterministic starts, \((0,0,0,0)\), \((-1,0,-1,0)\), and \((-1,-0.5,-1,0.5)\), and keep the converged finite solution with the best likelihood. Use the same optimizer settings and status rules online and offline. Report a failure if no start converges to a finite solution. Mark successful fits within \(10^{-4}\) of a bound as boundary hits and display that status separately. Require \(T\ge2\) and finite covariates for fitting. Keep a likelihood-only Forward evaluation path that avoids building UI traces during optimization. Measure live-fit runtime in the deployed app.

## Offline Monte Carlo study

Run four cells crossing \(T\in\{100,500\}\) with low and high emission separation. Use 100 independent repetitions per cell and a fixed master seed, 615. Derive a deterministic independent RNG stream for each cell and repetition. Hold truth, initial distribution, covariate generation and fitting procedure fixed. The analysis asks whether increased sequence length improves parameter recovery at each emission separation and how much recovery differs between the two separation levels.

Provide a documented script that regenerates committed result data. Store one record per attempt with scenario, replicate and seed information, coefficient estimates when available, likelihood, convergence status, and boundary flag. Report attempted and successful counts, failure rate over all attempts, and boundary hits among successes. For each coefficient, compute bias as the mean signed estimation error and RMSE as the square root of the mean squared estimation error over successful fits, including boundary hits. Display the denominator and leave summaries unavailable when no fit succeeds.

In the web app, read the precomputed results and let the user choose a coefficient. Show all four estimation distributions with the true value marked and a table of bias, RMSE and optimization outcomes. Use the documented offline command for the full experiment. Live batch simulation is a stretch goal.

## Verification and acceptance

- With pytest, enumerate all hidden paths for short sequences (\(T\le8\)). Independently verify Forward likelihoods and prefix probabilities, Backward suffix likelihoods conditional on each state, smoothing marginals, and the Viterbi path's joint score and optimality. Test deterministic tie handling separately.
- Test trace reconstruction for an interior step and verify the \(t=1\) and \(t=T\) boundary explanations. Cover \(T=1\), deterministic probabilities, impossible observations, and finite long-sequence log likelihood for a model with strictly positive probabilities.
- Verify that time-varying transitions match direct enumeration on a short sequence and reduce to homogeneous inference with zero slopes. Test a seeded simulation for repeatability and exercise optimizer success, failure and boundary reporting. Check study summaries on small fixtures that include failed runs.
- Checkpoint smoke test. Load the preset, click a Forward node and confirm the slider, state selector, plot and formula update. Switch to Viterbi and compare the same node. Step through traceback, then verify the Backward reverse step and the Smoothing table. Generate a seeded simulation and confirm the sequence persists during view changes.
- Final smoke test. From the public app URL on a fresh session, complete the checkpoint workflow, fit a preset sequence, and explore all four study conditions. From a fresh clone, follow the README to install dependencies, run pytest, launch Streamlit, and regenerate the study results. Document actual runtime and any limitations.

## Build order and submission

1. Implement the simulator, inference routines and independent enumeration tests. Expose arrays and candidate scores through a structured trace for the UI.
2. Build a thin Streamlit interface with one canonical selection. Verify Plotly node selection and session state early in a minimal two-state trellis. Use unique node identifiers and make edge traces noninteractive with respect to selection. Finish the checkpoint workflow before extending the model.
3. Add covariate simulation, likelihood fitting, the offline study script and the two final views. Keep a shared preset definition so the app and study cannot drift.
4. Publish the repository and deploy on Streamlit Community Cloud. Include a README, dependency versions, a license, the public app link and commands for local run, tests and study reproduction. Keep an honest record in AI_USAGE.md of the CLI or IDE agent workflow, key prompts or decisions, failures, corrections, and human verification. Record the 5–10 minute video showing the trellis comparison, one covariate fit, the recovery study, and how the agent-built implementation was verified.

Keep manual sequence input, additional hidden states or symbols in the UI, joint emission estimation, extra diagnostic studies, and trellises for Backward and Smoothing outside the required scope.

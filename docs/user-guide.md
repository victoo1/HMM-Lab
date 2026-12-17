# HMM Lab user guide

[Open the app](https://hmm-lab.onrender.com/model) · [Home and local installation](../README.md) · [Developer tutorial](agentic-coding-tutorial.md)

Start with a question. If the first observation is zero, how likely is it that the system started in state 1? Would your answer change if you later observed four consecutive ones? You can answer both questions in Lab 1 without installing anything.

| I want to… | Start here |
|---|---|
| Follow a calculation or analyze my own binary sequence | [1. Model and inference](#1-model-and-inference) |
| Understand why a likelihood becomes zero | [2. Numerical computing](#2-numerical-computing) |
| Estimate parameters and compare starting points | [3. Learning and optimization](#3-learning-and-optimization) |
| Judge whether estimates recover known parameters | [4. Evaluation](#4-evaluation) |
| Interpret a fitted model on daily rainfall data | [5. Application](#5-application) |

**Reading the display.** At time *t*, the hidden state *S* is either 0 or 1. You see an observation *Y*, also 0 or 1. The initial distribution π gives the probabilities of the first state. A transition probability describes the next state given the current one. An emission probability describes the observation given the current state. Time begins at 1. Logarithms are natural.

You can open any lab directly. A simulation in one lab does not automatically supply the data for another. After editing inputs, use the corresponding run button. Until the calculation finishes, visible results may still describe the previous run.

## 1. Model and inference

[Open Lab 1](https://hmm-lab.onrender.com/model) · [Screenshot](screenshots/lab1.png)

### Inspect the preset

1. Choose **Preset → Load preset**. Check the committed model on the left. Both states start with probability 0.5, each switches with probability 0.1, and the probabilities of observing 1 are 0.2 and 0.8. The observations are `0 1 1 1 1`.
2. Compare the two log likelihoods at the top. Forward and Backward should both give **−3.0988**. They evaluate the same observations in opposite directions.
3. Choose **Forward**. Click the lower node at time 2. Scroll to **Worked recurrence**. The two incoming contributions use the previous joint probabilities 0.4 and 0.1. Multiplying their weighted sum by the emission probability gives `(0.4 × 0.1 + 0.1 × 0.9) × 0.8 = 0.104`. Its log is about −2.2634. This joint probability has yet to be normalized.
4. Switch to **Backward**. Begin at the last column and step left. The terminal backward probability is 1 (log 0) because there are no future observations. Select a node to see which later observations enter its calculation.
5. Choose **Smoothing** and select time 1, state 1. Look for **0.625** on the trellis. Select the corresponding table cell or use the arrow keys on the trellis to explore neighboring times. The selected time and state should follow your choice.
6. Switch to **Viterbi**. Start at the final time and follow the pointers left. The best path is `1 1 1 1 1`, with log score **−3.6166**. This score includes only one path. The likelihood includes every path.

**Answer to the opening question.** Using only the first observation, the conditional probability of state 1 is `0.1 / (0.4 + 0.1) = 0.2`. This is filtering. Using all five observations gives about 0.6245. This is smoothing. Four later ones favor state 1, and switches are rare. At the last time both methods have the same information and agree at approximately 0.956. Rounding explains the different numbers of digits across displays.

### Simulate or upload data

Choose **Simulate**, set the length to 12 and the seed to 615, and click **Simulate & run inference**. Predict the states before choosing **Reveal simulated truth**. Repeat with the same inputs to reproduce the sequence. A disagreement with the simulated path can occur even with correct parameters because both states can emit the same symbol.

For a first upload, save the following as a plain text file named `example.csv`.

```csv
observation
0
1
1
1
1
```

Choose **Upload CSV**, select the file, check the model settings against the preset, then click **Run inference on upload**. With matching parameters, compare the two likelihoods to the preset. For sequences longer than 30 observations, move the displayed window to inspect later times. The likelihood still uses the entire sequence.

- Use a comma-separated header and 1–5,000 data rows within 1 MB. Supply binary `observation` values in time order.
- An optional binary `state` column provides comparison labels. It does not tell the algorithm which state to choose.
- An optional numeric `covariate` column enables varying transition probabilities. Include at least two rows and enter finite values. The value in row *t* controls the transition to row *t + 1*. The final value has no outgoing transition.
- The browser parses the file and sends observations and any covariates to the server for calculation. Use non-sensitive data on the public site.

## 2. Numerical computing

[Open Lab 2](https://hmm-lab.onrender.com/numerical) · [Screenshot](screenshots/lab2.png)

Choose each example and press **Run comparison**. Check the first event reported, then inspect the corresponding region of the curves.

| Example | What to look for |
|---|---|
| Short | The two calculations should agree closely while ordinary probabilities are well represented. |
| Long | With length 2,000 and seed 615, the first subnormal appears at step 1,134. The ordinary computation reaches zero at 1,209. The stable log likelihood at that step is about −751.54. |
| Impossible | At step 3 the model truly assigns zero probability to the observations. Even stable arithmetic must report an impossible sequence. |
| Custom | Shorten a long run and repeat. A sequence can end before either numerical event occurs. |

Subnormal numbers are positive with reduced precision. Underflow to zero loses the remaining probability. The worked log-sum-exp calculation shows how subtracting the largest log term before exponentiating keeps the largest contribution representable.

## 3. Learning and optimization

[Open Lab 3](https://hmm-lab.onrender.com/learning) · [Screenshot](screenshots/lab3.png)

### Baum–Welch EM

1. Keep the default simulation length of 500, seed 615 and three starts. Select **Simulate & fit with EM**.
2. Compare the final likelihood and stopping reason across starts. In the reference run two converged and one reached 200 iterations. The highest likelihood identifies the best fit among those tried.
3. Move the iteration slider from the beginning to the end. Watch the transition and emission matrices change. The reference best trace rises from about −342.49 to −281.58 with no decreases. A nearly flat curve can indicate slow progress.
4. Compare the estimates with the simulation parameters. Swapping both state names everywhere leaves the likelihood unchanged. The comparison aligns labels after fitting. The algorithm learns from observations without seeing the true state sequence.

### Covariate HMM

Choose **Covariate HMM**, length 500, **High** separation and seed 615. Press **Simulate & fit**. Inspect the switching curves in both directions. Each uses a logistic function of an intercept plus a slope times the covariate. The simulated slopes are +0.8 for 0 → 1 and −0.6 for 1 → 0. Check whether the fitted curves move in the expected directions.

The initial probabilities and emissions are fixed here. High separation uses emission probabilities 0.15 and 0.85, low separation uses 0.35 and 0.65. The optimizer searches for four transition coefficients between −8 and 8. Check boundary flags even when convergence is reported.

Click **Compute slice**. Start with the 15 × 15 grid. Each point changes two coefficients while holding the other two at their fitted values. A broad region of similar likelihoods suggests several combinations explain the data similarly. This conditional slice is neither a confidence region nor a profile likelihood. Change the seed to 616 and refit. The previous surface should disappear. Compute a new one for this fit.

## 4. Evaluation

[Open Lab 4](https://hmm-lab.onrender.com/evaluation) · [Screenshot](screenshots/lab4.png) · [Saved records](../data/monte_carlo/full/)

The page reads a completed simulation study. You can inspect 400 fits without running them in the browser.

1. In **Design**, compare scenarios that differ in just one factor. Each row represents 100 independent replicates of a specified length and emission separation.
2. In **Bias and RMSE**, inspect individual coefficients. Bias averages signed errors, so opposite errors can cancel. RMSE squares errors before averaging and taking the square root.
3. Compare the distributions of estimates with the convergence diagnostics. Look for estimates at the limits of the allowed range.

| Length | Separation | Mean of four coefficient RMSEs | Fits at a bound |
|---:|---|---:|---:|
| 100 | Low | 5.011 | 79 |
| 100 | High | 1.526 | 8 |
| 500 | Low | 2.465 | 18 |
| 500 | High | 0.338 | 0 |

All fits converged, yet **105 of 400 (26.25%)** reached at least one bound. Count each fit once, even if several coefficients hit limits. Compare 79% with 0% before relying on the pooled figure. Longer sequences and more distinct emissions improved recovery in this experiment.

Download the CSV for individual fits and the JSON for summaries. To reproduce the study locally, follow the [README](../README.md).

## 5. Application

[Open Lab 5](https://hmm-lab.onrender.com/application) · [Screenshot](screenshots/lab5.png) · [Data source and preparation](../data/applications/README.md)

The default fit uses 3,653 daily precipitation observations from Ann Arbor, Michigan, station USC00200230, during 2015–2024. A wet observation means measured precipitation strictly above 0 mm. Trace amounts recorded as zero count as dry.

1. Load the saved fit. The log likelihood is about −2437.28. Compare the probability of a wet observation in the dry state (about 0.0012) with that in the wet state (about 0.839).
2. Change **Year**. Compare observed rain with the inferred states. Changing the display year leaves the ten-year model intact. A dry day can occur during a wet regime.
3. Read the diagonal transition probabilities. For a state with persistence *p*, the expected stay is `1 / (1 − p)`. Values near 0.6155 and 0.6913 give 2.60 and 3.24 days. These durations refer to hidden regimes.
4. For a smaller refit, set **First day** to 2024-01-01, **Last day** to 2024-12-31 and the threshold to 1 mm. Click **Refit model**. Check the dates, wet fraction and convergence status. To isolate the threshold effect, repeat on those same dates at 0 mm. The higher threshold cannot increase the observed wet fraction.
5. Choose **Restore default fit** to return to the saved decade. A full refit can take tens of seconds. The example describes historical patterns and does not provide a weather forecast.

## If something looks wrong

| Symptom | Next check |
|---|---|
| First visit takes a while | Allow the hosted service to wake up. Reload once if needed. |
| Editing a number has no visible effect | Run again and check which inputs the displayed result used. |
| CSV rejected | Try the five-row file above, then check headers, missing fields, size and binary values. |
| A probability is undefined | Check whether the conditioning observations were possible. An undefined conditional probability cannot be interpreted as zero. |
| Two fits give different answers | Compare seeds, starting values, stopping reasons, bounds and state labels. |
| A calculation fails repeatedly | Record the lab, settings, error and request ID if shown. Use a small public example when reporting the issue. |

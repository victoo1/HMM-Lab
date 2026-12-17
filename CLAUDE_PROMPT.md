# HMM Lab | Claude Code development brief

Complete all five labs of the BIOSTAT 615 interactive application. Read SPEC.md in full before editing. It is the authoritative specification. Follow Sections 13–15 for priorities, release timing and handoff. The deadline is December 17, 2026 at 3:30 PM ET. Reserve the final four hours, starting at 11:30 AM ET, for verification, fixes, recording and submission.

## Start or resume

Inspect git status, repository instructions, README.md, AI_USAGE.md, docs/agent-notebook.md, app.py, hmmlab/ and tests/. Preserve uncommitted user changes and historical records. Check existing plans and verify completed work before repeating it.

Run the baseline in PowerShell.

    & "$HOME/anaconda3/python.exe" -m pytest -q

A previous run reported 36 passing tests. Record the current result independently. Create or update CLAUDE.md for persistent instructions, PLAN.md for milestones and dependencies, and PROGRESS.md for a checklist keyed to SPEC.md. Briefly report gaps and start implementing immediately.

## Build and verify

Use React, TypeScript, Vite, Tailwind CSS, React Flow, Plotly.js and KaTeX with FastAPI, Pydantic and the existing native Python hmmlab engine. Implement statistical algorithms directly with NumPy and SciPy. Target a single Docker service on Render. Keep Streamlit runnable. Do not build a parallel Pyodide or GitHub Pages application.

1. Verify Forward and implement Backward, Smoothing and Viterbi with real traces. Compare against independent path enumeration and test edge cases.
2. Connect the Lab 1 preset to the real API. Smoke-test the production build early, then complete the linked trellis, formulas, plots and input workflows.
3. Implement numerical stability, EM and covariate fitting. Once the fitter passes validation, run a small reproducible Monte Carlo pilot, measure runtime and start the full offline study if feasible. Track progress and continue independent work while it runs.
4. Complete optimization diagnostics, the study page and the real-data application. Use actual results, label pilot counts accurately and document data provenance.

At every milestone, run relevant checks, fix regressions, update progress and continue to the next unblocked task. Do not stop after planning or one lab. Never weaken acceptance criteria or use placeholder results. Report major decisions and genuine blockers. Obtain explicit approval before pushing, publishing, deploying externally, changing repository visibility or performing destructive operations. Continue independent local work while waiting.

## Document the agentic workflow as you go

Read and preserve the existing notebook entries. After each meaningful milestone, append a short entry above the template in docs/agent-notebook.md. At session end, add any remaining outcomes and a resume point. Capture the following while the evidence is available.

- Date, tool, model if known, and an exact prompt excerpt or clearly labeled summary.
- Task, implementation, files changed and reasons for important statistical or engineering decisions.
- Actual failures or wrong turns, how they were detected, what changed and how the correction was checked. Pay particular attention to numerical stability, inference, optimization, testing and frontend integration.
- Commands, observed results, test counts and measured runtimes when available. Link relevant files, existing commits or redacted session evidence.
- Remaining limitations, long-running jobs and the next action. Separate agent actions from decisions and checks the student explicitly reported.

Keep AI_USAGE.md as a concise 1–3 page academic report. Select 3–5 representative episodes, including at least one genuine wrong turn. Explain tools and models, approximate contributions, how tasks were specified and reviewed, how multi-step work was managed, and how statistical correctness was checked. Link evidence. Leave the student's personal verification and 1–2 paragraphs of reflection for the student unless supplied in their own words.

Never invent conversations, model names, errors, human actions, results or reflections. Redact private details and secrets. Preserve reproducible examples for an optional standalone tutorial. Keep documentation incremental so it does not delay implementation or release.

## Release and handoff

Run the release checks in SPEC.md, including a clean build, backend and frontend tests, browser smoke tests across all five labs and a small study reproduction. Report any unrun checks and why. Deliver a lab-by-lab audit with evidence, reproducible launch and test commands, actual experiment counts, deployment status, unresolved limitations, a timed 5–10 minute video outline and remaining student actions. Distinguish prepared materials from verified deployment, recording and submission.

Begin now.

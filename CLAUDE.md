# CLAUDE.md — persistent agent instructions for HMM Lab

SPEC.md is the authoritative specification; CLAUDE_PROMPT.md is the execution brief. Do not duplicate them here.

## Environment (Windows, verified 2026-12-16)

- Python: project venv `.venv` created from `~/anaconda3/python.exe` with `--system-site-packages`
  (reuses Anaconda NumPy/SciPy/pandas/Streamlit; FastAPI and uvicorn installed in the venv).
  Run tests with `.venv/Scripts/python.exe -m pytest -q` (Anaconda base also works for engine tests).
- `python` on PATH is the Windows Store stub — never use it.
- Node.js is not installed system-wide. A portable Node lives at `~/tools/node-v26.15.0-win-x64/`.
  Prefix PATH with it before running npm (Bash: `export PATH="$HOME/tools/node-v26.15.0-win-x64:$PATH"`).
- Docker is not installed locally; the Dockerfile cannot be built on this machine.

## Rules

- Statistical code lives in `hmmlab/` (framework-independent). API handlers in `backend/` stay thin.
- Never fabricate results, test counts, timings, history, or student verification/reflection.
- Append milestone entries to `docs/agent-notebook.md` above the template; keep `AI_USAGE.md` 1–3 pages.
- No push, deploy, publish or visibility change without explicit user approval.
- Keep `app.py` (Streamlit fallback) runnable.

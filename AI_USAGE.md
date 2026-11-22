# AI Usage Log

This project is built with an AI coding agent. This file records what the agent did and what a human has verified. The two are kept separate on purpose.

## Session 1: 2026-11-22

**Tool:** Claude Code (VS Code extension), model Claude Opus 5.5.

**Prompt given to the agent (summary):** "Read SPEC.md. For this session, implement only: (1) two-state binary HMM simulation with a reproducible seed, (2) the log-space Forward algorithm, (3) a brute-force enumeration test for a short sequence, (4) minimal README and an honest AI_USAGE.md. Keep the structure simple. Run the tests and fix failures."

### What the agent wrote

All code and docs in this session were written by the agent:

- `hmmlab/model.py`, `simulate.py`, `forward.py`, `__init__.py`
- `tests/test_forward.py`
- `README.md`, `requirements.txt` and this file

### Key decisions made by the agent

- **General core, two-state builder.** `HMM` accepts any K states and M symbols. `A` can be a K×K matrix or a time-varying (T−1)×K×K array, as SPEC.md requires. The two-state binary UI parameters go through `two_state_binary`.
- **Log-space with exact −∞.** `safe_log` maps log 0 to −∞ without warnings. SciPy's `logsumexp` was checked before use and returns −∞ for all-(−∞) inputs without warnings.
- **Forward trace.** It stores the candidate scores `a_{t-1}(i) + log A[i,j]` for every node so the future UI can show incoming edges from algorithm output. There is also a separate trace-free `forward_loglik` for later optimization.
- **Undefined filtering without NaN.** When a prefix has zero likelihood, `filtered` is set to 0 for that row and `filtered_defined` is set to False. This avoids dividing by zero.
- **Independent enumeration oracle.** The brute-force test sums over all K^t paths in ordinary probability space. It shares no code with the Forward implementation.

### Failures and corrections

- All 31 tests passed on the first run, so no code fixes were needed. They also pass with `-W error`, which turns warnings into errors.
- An environment issue: `python` on this machine is the Windows Store stub, so the agent ran the tests with Anaconda's interpreter (`~/anaconda3/python.exe`).

### Human verification

*To be filled in by the student.* Record what you checked yourself here. For example: reading the Forward recursion against SPEC.md, rerunning `pytest`, or hand-checking a preset value.

The agent checked one value by hand. For the preset at t = 1 with y₁ = 0, the filtered probability is P(S₁=0 | y₁=0) = 0.5·0.8 / (0.5·0.8 + 0.5·0.2) = 0.8, and the code reproduces it.

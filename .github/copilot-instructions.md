# Copilot instructions for this repository

This repo holds an EEG rest-vs-task research project and a new demo app under
`demo/`. Follow `DEMO_SPEC.md` for the demo. These rules apply to every task.

## Never do
- Edit, move, or delete existing research code, checkpoints, data, or results
  (`preprocessing/`, `models/`, `data/`, root `*.py`).
- Retrain models, run experiments, or evaluate the fixed validation/test
  subjects for model selection.
- Recompute standardisation statistics from uploaded data.
- Disable or work around Windows Application Control or install unverified
  binaries. If an import is blocked, stop and report it.
- Claim clinical stress detection or a quantum advantage in code, UI text, or docs.

## Documentation logs
CHANGELOG.md, EXPERIMENT_LOG.md and EXPERIMENTAL_VALIDATION.md may be
appended to (never rewritten or reordered) only when I explicitly ask.
Each entry: date, purpose, exact command, interpreter and package versions,
inputs (SHA-256 for files from outside the repo), n, outputs, limitations.

## Where new code goes
demo/ for the demo app. analysis/ for research analysis scripts (read-only
use of saved results, new output folder, refuse to overwrite).

## Always do
- Inspect the existing function before wrapping it; say if it is batch-only or
  its signature does not fit.
- Work on one phase at a time and stop at the phase's acceptance check.
- Write tests with the code. The parity test against saved outputs must pass
  before API or UI work.
- Validate uploads (type, size, channels, sampling rate, duration).
- Keep demo dependencies in `demo/requirements-demo.txt`.
- Label outputs "rest vs task load (workload proxy)" and keep the
  not-clinical disclaimer visible.
- Tell me when something is a guess rather than something you verified in the code.

## Style
- Python 3.13 compatible, type hints, small functions, no global state in the
  inference module.
- Log stage names and timings for each job.
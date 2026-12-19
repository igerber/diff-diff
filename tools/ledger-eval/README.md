# Fit ledger evaluation

Runs isolated agents on one empirical task and measures what `FitLedger` records and what
the reports mention. `PROTOCOL.md` holds the questions, groups and measures; `RESULTS.md`
holds the findings and tables, and the known issues to fix before any new runs. Nothing here ships in the wheel, and the recorder writes
only to the local folder of its run.

## Set up (macOS, Homebrew Python 3.14)

1. Build the wheel from the commit in `data_pins.json` with
   `maturin build --release --features accelerate` and put it in `data/wheel/`. The pinned
   hash is that of the wheel used for the runs; a new build can differ and then needs a new
   pin.
2. Create the venv. The path is short on purpose: Claude Code ignores long temp paths.

   ```bash
   uv venv --python /opt/homebrew/bin/python3.14 ~/.ar/env
   uv pip install --python ~/.ar/env/bin/python --require-hashes -r tools/ledger-eval/requirements.lock
   uv pip install --python ~/.ar/env/bin/python --no-deps tools/ledger-eval/data/wheel/*.whl
   ```

3. Save a login token for the runs, in your own terminal (it is printed there):
   `claude setup-token`, copy the token, then
   `(umask 077; pbpaste > ~/.claude-eval-token)`. Delete the file when you are done.

## Run

`~/.ar/env/bin/python tools/ledger-eval/run_eval.py <command>`, in this order:

| Command | What it does |
|---|---|
| `data` | builds the panel, checks the pins, installs the recorder in the venv |
| `selfcheck` | runs `tests/test_ledger_eval.py` in the venv; a skipped test is a failure |
| `preflight` | two short agent sessions that check the isolation and the recorder |
| `pilot` | three uncounted runs |
| `run` | the 60 counted runs; needs a committed harness; resumes when run again |
| `judge`, `judge --second` | the judge, and the second judge's 15 runs |
| `analyze` | writes `runs/main/analysis.md` and `analysis.json` |

`judge` and `analyze` take `--set pilot`. Do not edit or commit in this worktree while
`run` is going. Downloads, runs and transcripts are gitignored.

## Files

| File | Content |
|---|---|
| `ledger_eval/recorder.py` | records estimation calls with `sys.monitoring`; runs in the agent's Python |
| `ledger_eval/agent_run.py` | isolation, one attempt, preflight |
| `ledger_eval/panel.py` | the data |
| `ledger_eval/judging.py`, `prompts/judge_*.md` | the judge |
| `ledger_eval/metrics.py`, `tables.py` | the measures |
| `roster.json` | which public functions estimate, and which the ledger covers |

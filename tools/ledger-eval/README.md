# Fit ledger evaluation

Runs isolated agents on one empirical task and measures what `FitLedger` records and what
the reports mention. `PROTOCOL.md` holds the questions, groups and measures of the first
evaluation, and `RESULTS.md` its findings (60 runs). `PROTOCOL-2.md` holds what differs in the
second one, about `report()` and the design lock, and `RESULTS-2.md` its findings (60 runs). The
harness now runs the second one. Nothing here ships in the wheel, and the recorder writes only to
the local folder of its run.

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

3. Copy the pinned Claude Code (`CLI_VERSION` in `agent_run.py`) to
   `~/.ar/cli/<version>/claude.app`, so that an update cannot remove it during the runs. It is the
   app bundle that `~/.local/share/claude/versions/<version>` points into.
4. Save a login token for the runs, in your own terminal (it is printed there):
   `claude setup-token`, copy the token, then
   `(umask 077; pbpaste > ~/.claude-eval-token)`. Delete the file when you are done.

## Run

`~/.ar/env/bin/python tools/ledger-eval/run_eval.py <command>`, in this order:

| Command | What it does |
|---|---|
| `data` | builds the panel, checks the pins, installs the recorder in the venv |
| `selfcheck` | runs `tests/test_ledger_eval.py` in the venv; a skipped test is a failure |
| `preflight` | three short agent sessions that check the isolation, the recorder and the project ledger |
| `pilot` | six uncounted runs |
| `run` | the 60 counted runs; needs a committed harness; resumes when run again |
| `judge`, `judge --second` | the judge, and the second judge's 15 runs; raw replies go to `*.replies.jsonl` |
| `analyze` | writes `runs/main-2/analysis.md` and `analysis.json`; reads what a person decided about unclear runs from `by_hand.json` |

`judge` and `analyze` take `--set pilot-2`. Do not edit or commit in this worktree while
`run` is going. Downloads, runs and transcripts are gitignored.

### Before new runs

- **Name new sets** in `BLOCKS` of `run_eval.py`. The commands refuse every other folder, so they
  cannot change the first evaluation's `runs/main` and `runs/pilot`. The harness at `def52916`
  reproduces its tables.
- **Move both pins:** the wheel (`WHEEL_COMMIT` in `run_eval.py`; delete the `wheel` section of
  `data_pins.json` and run `data`, which writes the new one) and Claude Code.
- **Bring `roster.json` up to date with the new wheel:** the list of functions, which `selfcheck`
  compares, and the `ledger` list, which it does not.

## Files

| File | Content |
|---|---|
| `ledger_eval/recorder.py` | records estimation calls with `sys.monitoring`; runs in the agent's Python |
| `ledger_eval/agent_run.py` | isolation, one attempt, preflight |
| `ledger_eval/panel.py` | the data |
| `ledger_eval/judging.py`, `prompts/judge_*.md` | the judge |
| `ledger_eval/metrics.py`, `tables.py` | the measures |
| `roster.json` | which public functions estimate, and which the ledger covers |

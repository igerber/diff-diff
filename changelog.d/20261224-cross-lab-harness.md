### Internal
- **Harness for the cross-lab reviewer evaluation**: `tools/reviewer-eval/run_cross_lab.py` runs the local
  AI review prompt on models of several labs, each in one macOS sandbox that lets only the model calls
  through. It records tokens and cost, and shows an estimate that must be approved before each run.
- **Preflight of the session-model evaluation**: a failing test run and an unrelated `Read` error no
  longer count as passed checks in `tools/model-eval`.

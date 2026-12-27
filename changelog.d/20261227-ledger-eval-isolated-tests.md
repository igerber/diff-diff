### Testing
- **Tests of the fit-ledger evaluation**: `tests/test_ledger_eval.py` skips again where `tools/` is
  absent. Since #1237 it failed to load there, which failed every job on main and in the nightly run
  that tests the installed wheel. The tooling workflow now also runs its suites on a copy of `tests/`
  and `diff_diff/` without the rest of the repository, so a pull request that changes only tooling
  shows such a failure before it is merged.

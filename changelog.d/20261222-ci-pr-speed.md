### Internal
- **Faster PR test runs**: a labeled PR now runs the oldest and newest Python on each OS
  (Linux x64 3.9 and 3.15, Linux ARM, Windows and macOS 3.11 and 3.15). Its regular jobs
  skip the slow-marked tests in their main test step, and two extra jobs (Linux x64 3.15
  and macOS 3.15) run only those; `tests/test_rust_backend.py` still runs in full in every
  regular job. A PR that changes `rust/`, `pyproject.toml` or the test workflow gets the full
  matrix once its test run starts, as do the nightly and runs by hand;
  `gh workflow run rust-test.yml -f lane=pr` runs the PR set by hand. GitHub's path filter
  still sees only the first 300 changed files, so a larger PR whose first 300 match none
  of the workflow's paths starts no test run (#1027).
  - The pure Python fallback runs in two halves side by side (`DIFF_DIFF_TEST_SHARD=k/n`
    in `tests/conftest.py`). The nightly checks that neither half takes more than 60% of
    the time (`tools/ci_fallback_balance.py`).
  - The Rust jobs no longer run `tests/test_rust_backend.py` a second time in their main
    test step.

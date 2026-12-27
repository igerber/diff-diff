### Internal
- **CI: one macOS Python test job per PR instead of three**: Python 3.11 and the slow-marked tests on
  macOS (except those in `tests/test_rust_backend.py`) now run in the nightly and in release checks,
  because GitHub runs at most 5 macOS jobs at once. PRs that change `rust/`, `pyproject.toml` or
  `rust-test.yml` still run every macOS job.

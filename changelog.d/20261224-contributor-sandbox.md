### Internal
- **Contributor code runs in a sandbox**: `/contrib-pr` builds, tests and lints a PR from a fork only in a
  throwaway container without a network or any folder of the maintainer's machine
  (`.claude/scripts/fork_sandbox.py`, image in `tools/fork-sandbox/`), and only commits that were read.
  The local AI review of such a branch can read nothing but the worktree, the shared git folder and the
  system's tools. `benchmarks/R/requirements.R` pins `synthdid` and `twfeweights` by commit and takes
  another CRAN address from `CRAN_REPO`.

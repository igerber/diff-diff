### Internal
- **The AI review accepts backlog issues as tracking.** An open GitHub issue that the maintainer wrote and
  labeled `backlog` now counts like a `TODO.md` row, in CI and in the local review with the Codex CLI. The
  list is fetched before each review by `.claude/scripts/backlog.py`; when that fails, the review says so and
  marks what it could not check. The local API backend sees only the titles, so it marks findings that an
  issue may cover as "tracking not checked". An issue that the PR itself closes does not count.

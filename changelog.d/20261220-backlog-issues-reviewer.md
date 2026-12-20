### Internal
- **The AI review accepts backlog issues as tracking.** An open GitHub issue that the maintainer wrote and
  labeled `backlog` now counts like a `TODO.md` row, in CI and in the local review. The list is fetched
  before each review by `.claude/scripts/backlog.py`; when that fails, the review says so and marks what it
  could not check. An issue that the PR itself closes does not count.

### Internal
- **CI: shorter waits for macOS runners.** A merge to main now runs two Linux jobs (Python 3.15
  and the pure Python fallback) instead of the full test matrix. PRs add Linux x64 on Python 3.10
  and drop macOS on 3.13. A nightly run, which can also be started by hand, covers the PR jobs
  plus macOS on 3.13 and Linux x64 on 3.12, and is skipped when the last one passed on the same
  commit. A new push to a labeled PR cancels its older test run. The `/bump-version` steps now
  run the full tests and the release build on the release commit before it is tagged.

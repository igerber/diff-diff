### Internal
- **CI AI reviews are handled in the session that pushed**: `/submit-pr` and `/push-pr-update` start
  `.claude/scripts/pr_review_watch.py`, which waits for the review in the background.
  `/address-ci-review` then verifies the findings, fixes the clear ones, reviews locally and pushes,
  at most 4 times before it goes back to the maintainer.
- **`/ai-review-local --backend api`** scans the exact prompt for secrets before sending it. Before, the
  scan ran separately and did not cover unchanged diff context.
- **The CI AI review names the commit it reviewed** in a PR's first comment too, not only in reruns.
- **`/ai-review-local`** compares against the PR's base on GitHub, or the default branch (`upstream`'s in a fork) and keeps its working files per
  worktree, so reviews in two worktrees no longer overwrite each other's diff.
- **A running CI AI review is no longer cancelled by an unrelated PR comment**, such as one from CodeQL.

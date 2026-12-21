### Internal
- New backlog items are GitHub issues labeled `backlog`; `TODO.md` and the blocked-work tables
  of `DEFERRED.md` only lose rows. A new `Backlog rows` job in the Lint Gate fails a PR that
  adds, copies or rewords a row, or any other line below the files' headers (new rows of the
  Decision record excepted), compared with the merge base. `.claude/scripts/backlog.py list`
  prints the remaining rows and the open issues together. `CLAUDE.md`, `CONTRIBUTING.md` and the
  review and PR commands now say to file an issue instead of adding a row.

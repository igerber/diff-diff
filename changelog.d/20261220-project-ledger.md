### Added
- **Project ledger: `FitLedger.project_on()` records the fits of every process in
  a project.** Off by default and turned on once by the user. From then on each
  Python process that works in the project and imports diff-diff writes its fits
  to a file in `.diff-diff/records`, across scripts, sessions, agents and git
  worktrees. `FitLedger.from_project()` reads all of them as one ledger and
  `FitLedger.project_off()` stops recording and keeps the records. Nothing leaves
  the machine, git ignores the folder unless `shared=True` is given, and each
  process that records says so in one line on stderr.
  - `DIFF_DIFF_LEDGER=off` turns it off for a process and the processes it
    starts afterwards (a `multiprocessing` forkserver keeps the environment it
    started with),
    `DIFF_DIFF_LEDGER=<project folder>` records to a project from another folder,
    and `DIFF_DIFF_LEDGER_LABEL` names the agent or session.
  - The files hold settings as given and data columns and arrays as digests. They
    hold no data rows, command lines, absolute paths or error messages.

### Changed
- **`FitLedger` stores less of the data in an entry.** Arrays and category names
  anywhere in a setting or argument are stored as digests, `data` given as a list
  or dict is marked as not recordable, and a list, tuple, set or dict with more
  than 200 values is stored as its length and a digest. A custom `l_vec` in
  `HonestDiD` is recorded as "Custom l_vec" in the result, without its numbers.

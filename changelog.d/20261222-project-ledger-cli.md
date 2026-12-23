### Added
- **`python -m diff_diff ledger on | off | status | show`: the project ledger from a
  terminal.** `on` and `off` change the project's setting as `FitLedger.project_on()`
  and `FitLedger.project_off()` do, `status` says which project is in use, how it was
  found and whether it records, and `show` prints the summary and one line per fit
  from every process. Each takes the project folder as an optional last argument.
  The command itself records nothing and leaves `DIFF_DIFF_LEDGER` alone; it says on
  stderr when that variable in the shell sends new processes elsewhere. Exit code 1
  when there is no project ledger or `show` finds that the records do not verify.
  When the reader of stdout goes away (`ledger show | head`), each command still does
  its work and keeps its exit code.
  `on` and `status` say what the project's ignore file tells git, and that files
  already in git's index, committed or staged, stay there (`git ls-files --
  ":(icase).diff-diff"` lists them, whatever the letter case).

### Fixed
- **Project ledger notices on stderr** (`diff-diff: recording fits in ...`) print
  control characters in a folder name as spaces, so a folder name can no longer
  move or hide text on the terminal.

### Documentation
- **Tutorial 36, Project Ledger**: one analysis split over three scripts with the
  project ledger on, read back as one ledger, with what `verify()` shows after a
  record is edited and what the ledger cannot show.
- **The practitioner guide for AI agents** (`get_llm_guide("practitioner")`) says how
  to tell that a process records to the project ledger, that turning it on is the
  user's decision, to set `DIFF_DIFF_LEDGER_LABEL` for each agent, and, in Step 8, to
  report every specification of the analysis that the ledger lists. It and
  `llms.txt` tell agents to open `with FitLedger()` around the analysis unless they
  know their process records: a project that is on does not record a process started
  with `DIFF_DIFF_LEDGER=off`, or one that imported diff-diff while recording was off, until
  it restarts or turns recording on itself.

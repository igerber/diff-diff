### Internal
- **`/worktree-new` builds the venv with a Python in `>=3.10,<3.16`**: step 5
  now uses the first of `python3`, `python3.15` ... `python3.10` inside that
  range. The pinned dev tools need 3.10, `requires-python` excludes 3.16, and a
  bare `python3` could resolve to an activated 3.9 venv. Selection and install
  run as one shell call, so the chosen interpreter reaches the install; if none
  is found, the step stops and asks the user to put one on `PATH`. The editable
  install now spells the target `"${WORKTREE_PATH}[dev]"`, because zsh read
  `"$WORKTREE_PATH[dev]"` as an array subscript and passed pip an empty
  requirement.
- **`/worktree-new` re-derives the worktree path in each shell call**: later
  steps start from the Step 2 derivation lines, substituting only the
  validated name, instead of pasting the resolved path (whose parent
  directory is unvalidated) into shell source. The main checkout now comes
  from `git rev-parse --git-common-dir`, which keeps a path with a newline
  intact and checks git's exit status, in place of a `git worktree list |
  head | sed` pipeline. Step 5 exits nonzero before any write when the path
  does not resolve to the worktree directory, and runs pip as
  `python -m pip` rather than through the `bin/pip` launcher, which pip writes
  as a `/bin/sh` script embedding the path when it contains spaces.
  `tests/test_command_contract.py` runs the step 5 block under zsh and bash
  with stub tools and a checkout path holding spaces, `$`, a backtick and a
  quote, and checks the interpreter bounds against `pyproject.toml`.

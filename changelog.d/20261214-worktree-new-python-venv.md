### Internal
- **`/worktree-new` builds the venv with a Python in `>=3.10,<3.16`**: step 5
  now uses the first of `python3`, `python3.15` ... `python3.10` inside that
  range. The pinned dev tools need 3.10, `requires-python` excludes 3.16, and a
  bare `python3` could resolve to an activated 3.9 venv. Selection and install
  run as one shell call, so the chosen interpreter reaches the install; if none
  is found, the step stops and asks. The editable install now spells the target
  `"${WORKTREE_PATH}[dev]"`, because zsh read `"$WORKTREE_PATH[dev]"` as an
  array subscript and passed pip an empty requirement.
  `tests/test_command_contract.py` runs the selector against stub interpreters
  and checks its bounds against `pyproject.toml`.

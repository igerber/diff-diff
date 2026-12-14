### Internal
- **`/worktree-new` builds the venv with Python 3.10 or later**: step 5 now uses
  the first of `python3`, `python3.14` ... `python3.10` that is at least 3.10.
  The pinned dev tools need 3.10, and a bare `python3` could resolve to an
  activated 3.9 venv. If no such interpreter is found, the step stops and asks.
  The editable install now spells the target `"${WORKTREE_PATH}[dev]"`, because
  zsh read `"$WORKTREE_PATH[dev]"` as an array subscript and passed pip an empty
  requirement. `tests/test_command_contract.py` pins both.

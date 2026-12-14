### Internal
- **`/worktree-new` builds the venv with a Python in `>=3.10,<3.16`**: step 5
  uses the first of `python3`, `python3.15` ... `python3.10` inside that range,
  instead of a bare `python3` that could resolve to an activated 3.9 venv (the
  pinned dev tools need 3.10). Selection and install run as one shell call, and
  the step stops and asks when no interpreter is in range. The editable install
  runs from inside the worktree as `pip install -e '.[dev]'`, because zsh read
  `"$WORKTREE_PATH[dev]"` as an array subscript and passed pip an empty
  requirement.

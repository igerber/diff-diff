### Internal
- **`/worktree-new` opens the new worktree's session in AgentSpire**: step 7 calls
  `agentspire new-session` with the worktree and the venv start line. When the
  command is missing or does not succeed, it prints the line to paste as before,
  now with the path shell-quoted so a path with spaces works.

### Fixed
- **`simulate_mde()` no longer returns an effect without its own power**: when power stayed below
  the target at every effect of the automatic search, `mde` and the warning named twice the last
  effect it had doubled to, while `power_at_mde` belonged to that last effect. Now all three refer
  to the largest effect tested, and the search stops there. So far it went on to bisect below the
  untested effect and could, with the same warning, still find an MDE between 512 and 1024 times
  `sigma`; for an MDE that large, pass `effect_range` or a larger `sigma`. Fixes #1466.

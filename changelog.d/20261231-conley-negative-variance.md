### Fixed
- **The ATT of `TwoWayFixedEffects` and `DifferenceInDifferences` and the cohort effects of `SunAbraham` with `vcov_type="conley"`: no standard error of 0 for a negative variance.**
  A Conley kernel, mostly `"uniform"`, can give a negative variance. The standard error was
  then reported as 0. It is now NaN, like the rest of the inference, and a warning names the
  estimates. `LinearRegression` returns NaN as well. Estimates and all other standard errors
  are unchanged. (#1403)
- **`simulate_mde()`: simulated studies without inference count as non-rejections.** They were
  left out of the power of a search step, so that the minimum detectable effect could come out too
  small. `simulate_sample_size()` already counts them. This concerns studies with one cluster or
  unit on a side, covariate slopes that are not identified, or a negative variance.
- **`simulate_mde()`: when no effect reaches the target power, `mde` and `power_at_mde` belong to
  the same effect.** The search returned twice the largest effect it had tried, with the power of
  that one. It now returns the largest effect itself. The warning names it, and the search stops
  there. (#1466)

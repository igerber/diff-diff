### Fixed
- **`ContinuousDiD` covariate-adjusted standard errors no longer change when a
  covariate is shifted by a constant**: with `covariates` and
  `estimation_method="reg"` or `"dr"`, a covariate whose mean was about `1e5`
  times its standard deviation or more changed the standard errors without a
  warning, and under `dr` it also raised false convergence and separation
  warnings from the propensity model. Covariates are now centered at the
  control mean before fitting. Point estimates do not change; standard errors
  on ordinary data move only by rounding.

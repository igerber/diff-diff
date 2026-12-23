### Fixed
- **`ContinuousDiD` covariate-adjusted results no longer change when a
  covariate is shifted by a constant**: with `covariates` and
  `estimation_method="reg"` or `"dr"`, a covariate whose mean was about `1e5`
  times its standard deviation or more changed the standard errors without a
  warning, and under `dr` it also raised false convergence and separation
  warnings from the propensity model. At about `1e8` the point estimates moved
  as well. Covariates are now centered at the control mean before fitting.
  Other fits keep their point estimates, and their standard errors move only
  by rounding, except in cells whose control design is rank-deficient and
  whose treated covariates fall outside what the controls span (covariates
  collinear among controls only, or a covariate constant among controls that
  takes other values among treated units): those cells do not identify the
  counterfactual, the rank rule may now drop a different column, and the
  results can differ.

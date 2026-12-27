### Fixed
- **Propensity fits with a covariate whose level is large next to its spread, such as a Unix timestamp**:
  the logit solver lost its intercept, so `ipw` and `dr` fits (`CallawaySantAnna`, `LWDiD`,
  `TripleDifference`) and `DMLDiD` with its default learners gave a wrong ATT and standard error with no
  warning, and `LWDiD` with `psm` gave a wrong ATT. In 200 simulated panels with a timestamp covariate, the 95% interval of
  `CallawaySantAnna` with `ipw` covered the true effect in 1% of the fits; it now covers it in 95%, as
  when the covariate is centered. Fits on covariates and weights of ordinary
  level and scale are unchanged up to rounding.
- **`LWDiD` `ipw` and `dr` standard errors with such a covariate**: the correction for the estimated
  propensity inverted a cross-product of the raw covariates and lost its accuracy. It now centers them. On a
  panel whose outcome follows the covariate closely, the SE was 1.60 instead of 0.10.
- **`ContinuousDiD` `dr` with nearly collinear covariates and near-separation**: the propensity fit now keeps
  a direction it used to drop to rounding, and the standard error follows it.
- **`CallawaySantAnna` and `TripleDifference`: the rank-deficiency warning of the standard errors** now says
  that they may be wrong when a covariate has a level far larger than its spread, and to subtract its mean.
  That of `CallawaySantAnna` no longer suggests `n_bootstrap`, which uses the same calculation.
  For staggered `TripleDifference` it adds that the ATT may be wrong too where a cell has several comparison
  groups, whose weights come from the same calculation.
- **Logit fits with a covariate in very large units** (a centered timestamp in nanoseconds) could stop
  after one iteration with no warning. The solver now also waits for the fitted values to settle.
- **False propensity warnings for covariates far from zero, such as a year**: "Large coefficients detected"
  no longer depends on the level of a covariate, and a steep slope on a covariate in small units (a
  timestamp, an income) now triggers it as it does at a standard deviation of 1. "Logistic regression did
  not converge" is no longer raised when only rounding in the intercept kept the solver from stopping.

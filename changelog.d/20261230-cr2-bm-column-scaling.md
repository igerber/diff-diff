### Fixed
- **`vcov_type="hc2_bm"` with a cluster: results no longer depend on a covariate's units** (#1390).
  With a covariate in large units, such as GDP in dollars, rounding changed the standard error,
  p-value and interval, and with very small units the p-value could be missing. The calculation now
  uses an orthogonal decomposition of the design. This also corrects fits with nearly collinear
  covariates, such as a birth year with its square and cube, where standard errors of weighted fits
  could be more than 60% off and p-values could be missing.

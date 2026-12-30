### Fixed
- **`vcov_type="hc2_bm"` with a cluster: results no longer depend on a covariate's units** (#1390).
  With a covariate in large units, such as GDP in dollars, rounding changed the standard error,
  p-value and interval, and with very small units the p-value could be missing. The calculation now
  scales each column of the design first. Covariates that are nearly collinear, such as a birth
  year with its square and cube, also give more accurate standard errors.

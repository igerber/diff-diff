### Fixed
- **`ChangesInChanges` with covariates no longer depends on a covariate's level and units** (#1066).
  With `method="cic"` and `"qdid"`, neighbouring quantiles often share one fitted line, above all in
  cells of fewer than about 100 observations. Rounding then decided the conditional rank of an
  observation, and adding a constant to a covariate or changing its units moved the ATT and the
  quantile effects without a warning (in an example with 40 units from 5.14 to 4.93). Predictions
  that differ by rounding only are now treated as equal and ordered by quantile, like R's `quantreg`
  orders equal ones, and the covariates are centred and rescaled inside the fit, which also removes
  the dependence on a level of `1e7` standard deviations with repeated cross-sections. Estimates,
  standard errors and the support warning of fits with covariates can change, mostly in small cells.
  Fits without covariates are unchanged.

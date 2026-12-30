### Fixed
- **`ChangesInChanges` with covariates: one covariate value far from the others no longer hides
  them** (follow-up to #1384, which introduced this). Since #1384 the covariates
  were divided by their largest deviation before the quantile regressions. With one value about
  `1e9` times larger than the others, the others fell below the solver's tolerance and the fit lost
  the covariate, and no warning said so. #1384 also read predicted quantiles within `1e-12` of each other
  as equal, which hid real differences between predictions of about `1e10` or more. The unit is now
  the typical deviation, each regression line is corrected to pass exactly through its observations,
  and the tolerance is `2e-15`. Other fits with covariates change by rounding only, except where
  several quantile regression lines are equally good.

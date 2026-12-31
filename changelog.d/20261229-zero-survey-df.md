### Fixed
- With one primary sampling unit per stratum, `lonely_psu="adjust"` can give
  finite standard errors even though the survey has zero degrees of freedom.
  `TwoWayFixedEffects` event studies, `SunAbraham` and
  `LinearRegression.get_inference()` now warn and report NaN for t-statistics,
  p-values and confidence intervals under Taylor linearization. Estimates
  and available standard errors are unchanged. Fixes #1400.

### Fixed
- **`ContinuousDiD` survey standard errors when treated units share one PSU**: under a
  `survey_design`, a treated cohort whose positive-weight units (two or more) all lie in one PSU
  (or carry the same replicate-weight ratios) left that PSU's shocks out of the variance, so the analytical and
  bootstrap SEs were finite and understated, with no warning (one cohort of 20 in one PSU:
  overall-ATT mean SE 0.57 against a sampling SD of 1.54). Those SEs are now NaN, along with the
  t-statistic, p-value and confidence interval, for every estimate the cohort's cells enter,
  including the event-study bins; point estimates are kept and the fit warns once. On a discrete
  dose the same applies to the units at one dose level, and only the `ATT(d)` and `ACRT(d)` that
  depend on that level (and the overall ACRT when it does) lose their inference. Treated units in
  certainty or full-census strata are exempt. The replicate-weight test for "one cluster", shared
  with the control-side rule, now tests for exact sharing (ratios equal up to floating rounding), so it depends neither on
  unit order nor on the variance scale. See REGISTRY ContinuousDiD Note #15. The spline
  analog, where one PSU supplies all the doses in a region of the curve, is tracked in #1011.
  Fixes #981.

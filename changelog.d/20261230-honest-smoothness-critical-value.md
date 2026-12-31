### Fixed
- **`HonestDiD(method="smoothness")` gave wrong or NaN intervals, or raised `OverflowError`, for
  fits with finite degrees of freedom**: this affected `M > 0` on survey fits and clustered
  fits. Once the largest possible bias was about twice the standard error, the critical value was
  wrong without a warning, and for larger ratios often NaN; with several hundred degrees of freedom
  the calculation raised `OverflowError`. Intervals could be too narrow or too wide, or collapse to
  a point with very few degrees of freedom. `sensitivity_analysis()`, `DiagnosticReport` and
  `BusinessReport` use the same intervals. The critical value is now found by a search between two
  bounds that contain it, and checked; if it cannot be computed, the interval is NaN with a warning.
  Results for fits that use the normal distribution do not change; at `M = 0` they agree
  up to rounding, except that a very small `alpha`, such as 1e-15 or 1e-20, gave a wrong or NaN
  interval and no longer does. Fixes #1407.

### Fixed
- **`ContinuousDiD` spline SEs when a cohort's doses cover a narrow part of the pooled range**: the
  cohort's B-spline design is then nearly collinear, and the variance dropped a direction that the
  dose regression keeps. The SEs of `ATT(d)`, `ACRT(d)` and overall ACRT could be understated: with
  one cohort dosed on [5, 5.2] and another on [1.2, 9.2], the SE of `ACRT(5.1)` averaged 1.37
  against a sampling SD of 3.43 over 100 panels, and 95% intervals covered 65% of the time. They now
  use the directions the fit kept (mean SE 3.38, coverage 95%), for the analytical and bootstrap
  SEs. The "ACRT variance ... rank-deficient" warning is gone, since the variance no longer drops a
  direction of its own.
  Estimates, and the SEs of other designs, change only by rounding, apart from the next item.
  After the solver drops a basis column, a dose target is now withheld when it lies outside either
  the fitted directions or the full design's row space. Fixes #1044.
- **`ContinuousDiD` spline fits withhold the dose curve of a cohort whose dose range is too narrow to
  fit it**: when a cohort's doses cover about 1% or less of the pooled range (default cubic), the
  solver fits a lower-order curve, which was reported as the spline. With doses on [5.055, 5.145] of a
  pooled range [1.2, 9.2], `ATT(d)` at the top dose was 0.62 (SE 0.08) for a true 1.00. `ATT(d)`,
  `ACRT(d)` and overall ACRT are now NaN there, with a warning naming the cohort; the overall ATT and
  event-study estimates are unchanged. Under replicate weights their p-values and intervals can shift,
  because a withheld target no longer counts towards the shared survey degrees of freedom. A cohort whose doses form fewer tight groups than the spline needs is
  treated the same way between the groups. So is, with `num_knots >= 1`, the wrong curve fitted when so
  many units share the highest dose that an interior knot falls on it. The check covers curves that vary on the scale of the
  cohort's range: one with a much narrower spike at a knot, or with outcome noise millions of times
  smaller than the curve, can still be reported from the reduced fit. Fitting the cohort on its own,
  so that the knots span its own doses, or a lower `degree` can restore them.

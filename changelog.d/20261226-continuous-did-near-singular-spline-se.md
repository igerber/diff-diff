### Fixed
- **`ContinuousDiD` spline SEs when a cohort's doses cover a narrow part of the pooled range**: the
  cohort's B-spline design is then nearly collinear, and the variance dropped a direction that the
  dose regression keeps. The SEs of `ATT(d)`, `ACRT(d)` and overall ACRT could be understated: with
  one cohort dosed on [5, 5.2] and another on [1.2, 9.2], the SE of `ACRT(5.1)` averaged 1.37
  against a sampling SD of 3.43 over 100 panels, and 95% intervals covered 65% of the time. They now
  use the directions the fit kept (mean SE 3.38, coverage 95%), for the analytical and bootstrap
  SEs. The "ACRT variance ... rank-deficient" warning is gone, since the variance no longer drops a
  direction of its own. Estimates, and the SEs of other designs, change
  only by rounding, except at the solver's rank cutoff itself (a dose range of about 1% of the
  pooled one), where rounding decides whether the cubic term is fitted.
  After the solver drops a basis column, a dose target is now withheld when it lies outside either
  the fitted directions or the full design's row space. Fixes #1044.

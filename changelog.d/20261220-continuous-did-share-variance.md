### Fixed
- **`ContinuousDiD` standard errors include the sampling variability of the cohort
  shares and of the dose mix**: every aggregate weights its `(g, t)` cells by
  estimated cohort shares, and overall ACRT also averages over the treated doses
  that were drawn, but the analytical and the bootstrap standard errors treated
  both as known. With effects that differ across cohorts or doses the standard
  errors were usually too small: on 300 simulated panels of 240 units with cohort effects 1 and 3,
  the overall ATT's 95% intervals covered 65% (mean SE 0.043 against a sampling SD
  of 0.088) and now cover about 95%. Standard errors, t-statistics, p-values and
  confidence intervals change for the overall ATT, `ATT(d)`, `ACRT(d)` and the
  event study on fits with two or more treated cohorts, and for overall ACRT on
  nearly every fit, with and without survey weights or covariates. They usually
  grow, and can shrink. Point estimates do not change.
- `ContinuousDiD` now warns when the dose-response regression fits a treated unit
  exactly: the only unit of its cohort at a discrete dose level, or the only one that
  identifies part of the spline. The standard errors of `ATT(d)` and `ACRT(d)` at or
  near its dose and of the overall ACRT miss that unit's own sampling variance.
  Those still reported are usually understated.
- Results saved by an earlier version keep their stored standard errors; refit to
  update them. The exception is `aggregate("event_study")` on a saved result
  fitted with `n_bootstrap=0`, which recomputes its standard errors with the new
  term.

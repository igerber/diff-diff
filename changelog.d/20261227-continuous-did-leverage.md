### Fixed
- **`ContinuousDiD`: standard errors of the dose curve no longer ignore leverage.** Where a few units
  determine the curve (the highest of skewed doses, an isolated dose, a dose level with few units),
  the standard errors of ATT(d), ACRT(d) and the overall ACRT were too small: at the largest of 75
  lognormal doses the 95% interval of ATT(d) covered the true value 61% of the time, now 96%. These
  standard errors change in fits without a survey design or with weights only, a little in the middle of
  the dose range and more at its ends, with and without the bootstrap. Point estimates, the overall ATT and
  the event study do not change. The correction assumes the same noise at all doses. With strata, a
  finite-population correction, PSUs or replicate weights nothing changes, and intervals at such doses
  remain too narrow (#1290). (#1211)

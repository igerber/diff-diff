### Fixed
- **`ContinuousDiD`: standard errors of the overall ACRT, ATT(d) and ACRT(d) under strata, `fpc`, PSUs and replicate
  weights now follow a PSU that dominates the average over treated doses or over cohorts.** Before, they were too
  small there. The overall ACRT's average over the treated doses, and the cohort shares of all three when several
  cohorts contribute, are now computed again without each PSU, or in each replicate, with the fitted curve held fixed.
  With one dose per PSU, one PSU of 16 units beside six of 2 and a quadratic effect, the 95% interval of the overall
  ACRT covered the true value 76% of the time, now 90%: with few treated PSUs intervals can still cover less than 95%.
  The standard error can be too large there when the effect is linear in the dose or shocks are large; with many PSUs
  of similar size the change is small. Point estimates, degrees of freedom, and fits without a survey design or with
  weights only do not change. (#1446)
  - Inference for the overall ACRT is now NaN, with a warning, when one PSU holds all but a billionth of a
    contributing cohort's weight, or a replicate leaves the cohort without weight (for example BRR with a cohort's
    treated units in two PSUs), as for the overall ATT. A PSU in a census or certainty stratum is exempt.
    A degree-1 spline without knots, whose slope is the same at every dose, keeps its inference, unless one PSU holds
    the whole cohort (as before).
  - Inference for ATT(d), ACRT(d) and the overall ACRT is NaN when one PSU or replicate takes away all contributing
    cohorts at once and their effects differ.

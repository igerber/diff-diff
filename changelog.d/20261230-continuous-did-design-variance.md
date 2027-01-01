### Fixed
- **`ContinuousDiD`: standard errors of the dose curve under strata, `fpc`, PSUs and replicate weights add the
  variance that the residuals miss where few units or PSUs determine the curve.** With 20 treated PSUs of 5 units the 95% interval of ATT(d)
  at the largest dose covered the true value 63% of the time, now 94%; when one PSU holds all the units at the high
  doses, 52%, now 94%. The standard errors of ATT(d), ACRT(d) and the overall ACRT mostly grow, most at the highest doses. With units that the dose regression fits exactly
  and several post-treatment periods under strata or `fpc` they can fall, because a bound over the periods is replaced
  by the variance of the average. Under PSUs and replicate weights such units now have a variance too, and the dose
  curve's inference is NaN when nothing estimates it (it was too narrow, with a warning). The added part assumes the
  same noise at all doses. The curve's inference is also NaN, with a warning, when nothing in the data estimates a
  shock shared within a PSU (as many treated PSUs as spline terms, one dose each, and one certainty PSU of controls). Point estimates, and fits without a survey design or with
  weights only, do not change; the overall ATT and the event study have their own entry (#1015). (#1290, #1011)

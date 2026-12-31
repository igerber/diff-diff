### Fixed
- **`LWDiD` withholds inference that rests on one control unit for some covariate values** (#1316).
  When a category with treated units has a single control unit, or all its control units are in one
  cluster, the regression fits that unit exactly. Its noise was in the estimate but in no standard
  error, so `reg` with `hc1` or `cluster=`, `dr`, `ipw`, the common-timing bootstrap and
  `wild_cluster_bootstrap()` reported standard errors that were too small, without a warning. The
  estimate is unchanged; the standard error, t-statistic, p-value and interval are now NaN with a
  `UserWarning`, for each cell, cohort, event time and overall effect that this concerns.
  `vcov_type="classical"` keeps its inference, like for an arm of one unit, except with
  `n_bootstrap` and in staggered averages over cells with different units. To get a standard error
  from the other options, merge the category with another one or leave out the covariate.

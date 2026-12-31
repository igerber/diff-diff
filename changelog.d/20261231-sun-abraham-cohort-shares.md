### Fixed
- **`SunAbraham(vcov_type="conley")`: a negative variance of an average now gives NaN** with a
  warning that names the average, instead of a standard error of 0. Cohort-level standard errors
  and `cohort_shares="fixed"` keep the 0.
- **`SunAbraham`: the standard errors now include the sampling variance of the cohort shares.** The
  event-study rows and the overall ATT average cohort effects with weights estimated from the
  sample. The analytical and survey standard errors treated these weights as known, so intervals
  were too narrow when effects differ between cohorts and units are independent: with effects of 1
  and 3 the 95% interval of the overall ATT covered the true value in 73% of simulated panels, now
  96%. With clusters the standard error can also fall, when the two sources of error offset each
  other. Standard errors,
  t-statistics, p-values, intervals, `event_study_vcov` and, with `vcov_type="hc2_bm"`, degrees of
  freedom change; estimates, cohort-level standard errors, bootstrap and replicate-weight fits do
  not, nor do balanced panels with a single treated cohort. The new option
  `cohort_shares="fixed"` gives the earlier numbers, those of `fixest::sunab`. A saved design lock
  with `SunAbraham` and no bootstrap refits with the new default; to repeat the old one, call
  `lock.to_estimator()`, `set_params(cohort_shares="fixed")`, fit, and `lock.reconcile(...)`. The reconciliation lists
  `cohort_shares` as a setting that the lock does not have, with either value, also for a lock
  with a bootstrap, whose numbers do not change.
  The warning of `lock` for declared treated units now says that choosing among estimators
  overstated power by 6 percentage points or less in the simulations, instead of 5, because the
  study behind it includes `SunAbraham` (#979).

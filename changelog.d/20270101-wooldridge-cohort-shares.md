### Fixed
- **`WooldridgeDiD`: standard errors of averages count the sampling error of the cohort sizes**
  (#1117). The overall ATT and `aggregate()` weigh the cells by their sizes, which are estimates, but
  the standard errors took them as known. When effects differ between cohorts they were too small: in
  simulations with effects of 1 and 3 and little noise, the 95% interval covered the population effect
  in 65% of samples, now in 96%. With clusters or missing rows a standard error can also fall. All
  variance types, logit and Poisson, survey designs and the
  multiplier bootstrap are affected. The ATTs and the standard errors of the cells do not change, nor
  do those of an average over one cell. `WooldridgeDiD(cohort_shares="fixed")` gives the earlier
  standard errors, for example to compare with R's `etwfe`.

### Added
- **`WooldridgeDiD`: p-values and confidence intervals for `aggregate(weights="cohort_share")`**, which
  were NaN with a warning. `plot_event_study(weights="cohort_share")` draws the intervals. Where there
  is a p-value, a standard error at the rounding level of the outcome is now withheld (NaN), as in
  the other averages.
- **`WooldridgeDiD(cohort_shares=)`**: `"estimated"` (default) or `"fixed"`, as in `SunAbraham`. The
  results have it as a field and in `to_dict()`.

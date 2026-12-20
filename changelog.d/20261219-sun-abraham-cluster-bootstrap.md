### Behavioral Changes
- **`SunAbraham(cluster=..., n_bootstrap=...)` resamples the named clusters.** The
  bootstrap drew single units and ignored `cluster`, with no warning. With errors
  correlated inside clusters its standard errors were too small and it found effects
  that were not there: 22% of the time with 120 clusters of 5 units, at a nominal 5%.
  Standard errors, p-values and confidence intervals of these fits change. Weights-only
  survey fits are included. Fits without a named cluster draw what they
  drew before: units, or the PSUs of a survey design.
- Such a fit raises `ValueError` when a unit has rows in more than one cluster, also
  under a stratified or FPC design without a PSU. An event time or overall ATT that
  cannot be computed without one of the clusters has NaN inference, with a warning: for
  example when all treated observations are in one cluster. Naming the unit column
  resamples units, like the default, without that check. Without a survey design,
  `cluster_name` and `n_clusters` (also in `to_dict()`) report the resampled clusters.

### Fixed
- **`SunAbraham` bootstrap draws that cannot be estimated are dropped.** The pairs
  bootstrap replaced a failed draw by the original estimate, and both bootstraps did so
  for an event time that a draw did not contain, which shrank the standard errors. A draw
  with no treated or no never-treated observation counts as failed. Inference is NaN when
  fewer than half of the draws remain. Only fits with such draws change.
- A `SunAbraham` bootstrap draw in which a covariate is collinear with the treatment, though
  it is not in the sample, returned the effect without that covariate. The affected event
  times (and the overall ATT) of that draw are now missing.
- **`SunAbraham` fits with covariates no longer depend on the covariates' units.** On an
  unbalanced panel, a covariate that is nearly collinear with the treatment could give a
  wrong effect without a warning when its values were small (for example, in millions
  instead of units). This holds for all `SunAbraham` fits with `covariates=` under
  `vcov_type="hc1"` (the default) or `"conley"`; other results move by rounding only.
- `SunAbraham` with a survey PSU and a named `cluster` column of one value returned NaN
  bootstrap inference; the column is now ignored there.
- `SunAbraham` bootstrap draws no longer overwrite the unit column, so a weights-only
  survey fit whose weights are in that column gets the right standard error.
- A `SunAbraham` covariate whose name matched a column the fit adds (`__rw_boot_weight`,
  `_D_<cohort>_<event time>`) was replaced by that column; it is now kept.

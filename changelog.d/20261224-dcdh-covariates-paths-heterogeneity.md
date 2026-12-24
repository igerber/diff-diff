### Fixed
- **`ChaisemartinDHaultfoeuille(by_path=...)` ranks and estimates paths over switchers that
  have an observed comparison group at every horizon**, as R `DIDmultiplegtDYN` does. A
  path without comparison groups could be selected and return only NaN, and a path with
  some such groups averaged different groups at each horizon. The same applies to
  `paths_of_interest`. The warning about uneven paths is gone.
- **`ChaisemartinDHaultfoeuille.fit(trends_linear=np.True_)` turns linear trends on**; it was
  ignored with a warning. Values that are neither a bool nor `None` (such as `1`) now raise
  `ValueError` instead of being ignored.
- **`ChaisemartinDHaultfoeuille.fit(heterogeneity=...)` no longer reports differences between
  cohorts as heterogeneity**: a covariate that is constant within every switching cohort now
  gives NaN with a warning (it could give a precise, wrong coefficient), and one that varies
  little relative to its level is estimated correctly. Switchers without an observed
  comparison group at the horizon (for placebo lags, at the mirrored horizon) are left out of
  the regressions, as in R.

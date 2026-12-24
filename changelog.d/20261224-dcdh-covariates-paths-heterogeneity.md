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
  the regressions, as in R. When one switcher alone identifies the coefficient (no other group
  differs from its cohort), the coefficient keeps its value but its standard error and
  inference are NaN with a warning; the standard error left out that switcher's variance.
- **`ChaisemartinDHaultfoeuille(rank_deficient_action="silent")` no longer warns about a
  collinear covariate that no effect depends on.**
- **`ChaisemartinDHaultfoeuille.fit(covariates=...)` no longer reports effects that depend on
  a covariate coefficient the data cannot identify**: when a covariate moves alike for all
  groups that have not switched yet but differently for switchers afterwards, the fit gave
  the covariate an arbitrary coefficient. The groups with that first-period treatment are now
  excluded with a warning, and `fit()` raises `ValueError` when none are left. Collinear or
  time-constant covariates that do not affect the estimates still work. The check has a
  tolerance: a difference below about 1e-6 of the covariate's variation, or below the
  rounding error of its stored values, counts as zero, and an effect that rests on one is
  still reported (see the DID^X Note in the Methodology Registry).
- **`ChaisemartinDHaultfoeuille.fit(covariates=...)` with `trends_nonparam` or `trends_linear`
  estimates the covariate coefficients under those trends**, as R `DIDmultiplegtDYN` does.
  Estimates from such fits change and could be far off before.

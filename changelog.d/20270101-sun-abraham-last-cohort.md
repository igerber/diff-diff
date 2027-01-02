### Added
- **`SunAbraham(control_group="last_cohort")`** for panels in which every unit is eventually treated.
  The last-treated cohort is the control group, and only the periods before its treatment (less
  `anticipation`) are used, as in Sun and Abraham (2021), Equation 27. Never-treated units, if any, are
  controls as well. `results.control_cohort` names the cohort. `fit()` now also checks
  `control_group` when it was assigned on the estimator directly.

### Fixed
- **`SunAbraham`: inference is withheld when the standard error is at rounding level.** When the data left
  no sampling variance (for example an outcome without noise and the same effect in every cohort), the
  standard error was floating-point residue, and the fit reported a finite p-value, often near 0, without
  a warning. A positive standard error of at most `1e-12` of the outcome's largest magnitude is now NaN,
  with its p-value and interval and one warning, as in the other estimators; the estimates stay. The
  variance of the estimated cohort shares is not residue and is kept. This covers every variance type and
  survey designs, and the cohort effects of bootstrap fits. Fits without covariates now also remove the fixed effects with the precision
  of fits with covariates: on unbalanced panels, standard errors can change by about 1e-10 of their size.
  On sparse panels with an outcome in very small units, rounding error can still exceed the limit (#1083).
- **`SunAbraham` names a covariate that cannot be told apart from the treatment.** When a covariate
  coincides with the treatment of a cohort, for example a second program that started at the same place
  and time, its effect can be reported as an effect of the treatment. The only warning gave the number of a
  dropped column. A new one names the covariate and the affected effects. The estimates do not change (#1452).
- **`SunAbraham` with a categorical unit column**: categories without a row no longer count as dropped
  columns with `vcov_type` `"classical"`, `"hc2"` or `"hc2_bm"`. They caused a rank warning, or an error
  with `rank_deficient_action="error"`.

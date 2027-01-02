### Behavioral Changes
- **EfficientDiD standard errors, p-values and intervals change under the default
  `pt_assumption="all"`.** They now allow for the estimated weights, and analytical
  inference uses a t distribution with Welch-Satterthwaite degrees of freedom:
  `results.df_inference`, `df_used` in `group_time_effects` and the `df` column of
  `aggregate()`. Estimates do not change, and neither do fits with
  `pt_assumption="post"`. A new warning names a cohort or control group that counts as
  fewer than ten units, clusters or PSUs: standard errors can still be too small there.
  Frequency weights without a PSU count every copy of a row as a unit here too (#1367).
- **`EfficientDiD.hausman_pretest` warns when a cohort has fewer than five treated units (or
  clusters) per tested event time.** There it can reject valid parallel trends far more often
  than its level (#1508). The warning does not change the result.

### Fixed
- **EfficientDiD standard errors were far too small with many pre-treatment periods and
  few units.** With 20 treated units and 20 pre-treatment periods, 95% intervals covered
  the true effect in 56% of simulated panels; now in 92%. This also applies to
  covariates, `cluster=`, survey designs, replicate weights, the multiplier bootstrap and
  `EfficientDiD.hausman_pretest` (#1367).

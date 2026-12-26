### Behavioral Changes
- **`ChaisemartinDHaultfoeuille` survey fits: standard errors, p-values and intervals change**
  (#1123; the survey part of #954). The variance of each effect (horizons, placebo lags,
  `delta`, paths, `DID_M`) is now corrected for cohort means that are estimated from few or
  unequal PSUs, and p-values and intervals use the t distribution with the Satterthwaite
  degrees of freedom of that effect instead of the design's. They follow the variance that is
  reported: with linearization its strata, finite-population correction and `lonely_psu` rule,
  with replicate weights their scales. The PSU bootstrap, whose draws still ignore strata and
  the finite-population correction, combines its standard error with degrees of freedom on the
  same basis; its intervals are no longer percentile intervals. With equal PSUs and one
  adoption date, standard errors grow by about 12% with 5 PSUs per arm, 5% with 10, 3% with 20
  and 1% with 50; with four adoption dates, by 11% with 5 PSUs per date and 5% with 10. With
  unequal PSUs they can grow by half or more: adopters in PSUs of 8, 2 and 2 groups had 95%
  intervals that covered in 81% of simulated draws (74% with the bootstrap) and now cover in
  98%. Point estimates and fits without `survey_design`
  do not change.
- **Simultaneous bands of survey fits use the Bonferroni critical value**: the t quantile at
  `alpha / (2 m)` for the `m` horizons in the band, with the smallest of their degrees of
  freedom, instead of the quantile of the bootstrap maximum, which is unreliable with few PSUs.
  95% bands over 2 and 4 horizons covered in 84% and 75% of simulated draws with 5 PSUs per arm
  (31% and 8% where 2 comparison PSUs dominate) and now cover in about 95% or more. The band relies on
  the pointwise intervals. In large designs it is wider than a joint bootstrap band needs to be:
  by 2-6% with 40 or more PSUs per arm and 2 to 4 horizons, by 9% with 10 strongly correlated
  horizons. `sup_t_bands["method"]` is `"bonferroni"` and `summary()` says so. Fits without
  `survey_design` keep the sup-t band.
- **No inference where a single PSU carries the variance**: when cohorts whose groups all lie
  in one PSU carry more than 20% of the variance of an effect, its standard error, p-value and
  interval are NaN and a warning names it. Before, the standard error silently missed this
  part. The share assumes equally variable shocks per PSU and per group, so a small cohort in
  one PSU can stay below 20% although its true share is larger. It replaces the "Few
  comparison groups" and "cohort recentering removes most of the variance" warnings in survey
  fits.
- **`trends_nonparam` in survey fits**: a set cohort whose groups all lie in one PSU is
  centered on the mean of its cohort over all sets. One with most of its groups in one PSU,
  which was centered there too, now keeps its own mean.
- `ChaisemartinDHaultfoeuilleResults.event_study_df` is a dict `{horizon: df}` in survey fits,
  bootstrap fits included (before, one number, and `None` with the bootstrap).
  A row without an estimate or a standard error (withheld, or with unknown degrees of
  freedom) has no entry.
  `survey_metadata.df_survey` is still the design's. HonestDiD uses the smallest of its rows.
- HonestDiD on `ChaisemartinDHaultfoeuille` results warns when it leaves out a horizon or
  placebo lag that has an estimate but no standard error, because its default target then
  averages fewer horizons. The warning itself does not change the bounds; those of survey
  fits change through the new standard errors and degrees of freedom.

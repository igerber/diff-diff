### Fixed
- **`ContinuousDiD` pre-treatment cells with `base_period="universal"` and
  `control_group="not_yet_treated"` no longer use already-treated units as controls**.
  A pre-treatment cell `(g, t)` compares `t` with the base period `g - 1 - anticipation`,
  which is later than `t`. The control set kept every cohort not yet treated at `t`, so
  a cohort adopting between `t` and the base was used as a control although it was
  already treated at the base. Its effect entered the placebo estimate with the opposite
  sign, which showed up as a false pre-trend in the event-study leads (on a noiseless
  panel with a true placebo effect of 0, a cell of 5.0 with p near 0), with no warning.
  Controls must now be untreated, and outside their anticipation window, at both dates
  of the comparison (`first_treat > max(t, base) + anticipation`), the rule
  `CallawaySantAnna` uses. Only pre-treatment cells and event-study leads of this
  combination change: the mask change leaves post-treatment cells, the overall ATT and
  the other base-period and control-group combinations unchanged.
  - With a survey design (for example after `SurveyDesign.subpopulation()`), a
    pre-treatment cell whose remaining controls all have zero weight is dropped from
    the results without a warning, as any cell with no control weight already is. If
    that leaves no estimable cell, `fit()` raises `ValueError("No valid (g,t) cells
    computed.")` where it used to return the biased placebo cell.
  - Results saved by an earlier release keep their old pre-treatment cells and
    event-study leads until they are refitted.
- **`ContinuousDiD` no longer reports an understated standard error when a cell's
  control-side variance is not identified**. A `(g, t)` cell with a single
  positive-weight control, a control the covariate outcome regression fits exactly, or
  (under a survey design) all its controls in one PSU or replicate cluster has no spread in the control
  scores, so the analytical influence function and the multiplier bootstrap both left
  the control side's variance out (one never-treated unit: event-study SE 0.14 against
  a sampling SD of 1.51), with no warning. Point estimates are kept, but the standard
  error, t-statistic, p-value and confidence interval are now NaN for every estimate
  the cell's control side enters: the overall ATT, ATT(d) and the event-study bins,
  plus ACRT with covariates, with a rank-deficient spline design, or at the lowest level
  of a discrete dose. `fit()` warns once, listing the affected cells. Controls in a
  certainty or full-census stratum are exempt (their design variance is zero).
  - Refit saved analytical results: analytical results pickled by an earlier release
    that carry the post-fit aggregation kit lack the flag and keep the old finite SEs
    on `aggregate('event_study')`.

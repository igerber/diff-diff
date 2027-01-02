### Behavioral Changes
- **Staggered `TripleDifference`: small comparison cohorts no longer enter the variance-minimizing
  weights** (#1503). With `control_group="not_yet_treated"` a comparison cohort of one or two units
  could get nearly all the weight, because its estimated variance was near 0, and the standard error
  did not show it. A comparison cohort with fewer than 5 units in an eligibility group (plus one per
  covariate) is now left out of a cell while a larger one is there; PSUs count instead of units when
  the survey design names them. If every comparison cohort is that small, they are weighted by size.
  - Estimates, standard errors and aggregates change in designs with such a cohort. In simulations of
    a 50-state design the 95% interval of the overall ATT covered the effect in 63% of panels before
    and in 94% now. Fits whose comparison cohorts are all large enough do not change.
  - A cohort just above the minimum can displace several just below it, which costs precision.
  - One warning per fit names the cohorts that are left out or weighted by size. It replaces the
    "Small cell size" warnings about them. If only one comparison is usable and it is small, it keeps
    weight 1, and the cell keeps that warning when an eligibility group has fewer than 5 units.
  - `results.gmm_weights` has 0 for a cohort left out.
  - This deviates from R `triplediff`. Cells of a treated cohort with very few units still have
    standard errors that are far too small (#1133).

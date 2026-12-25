### Fixed
- **`ChaisemartinDHaultfoeuille.fit(trends_nonparam=...)` computes standard errors within state
  sets**: the variance cohorts now include the set, with a `sqrt(n/(n-1))` factor for cohorts of
  `n` groups (in survey designs, a factor for the number and sizes of its PSUs); a cohort with
  one group in a set, or mostly in one PSU, is compared with the same cohort in all sets. Differences in trends between sets went into the
  variance before, which could make the standard errors several times too large. Point estimates do not change;
  standard errors, p-values and confidence intervals of fits with `trends_nonparam` do
  (analytical, bootstrap, survey and `by_path`), except where every set cohort has one group or
  lies mostly in one survey PSU. When one PSU holds most of a cohort over all sets as well,
  standard errors can still be far too small, as before and as in fits without
  `trends_nonparam` (#1123); the Methodology Registry now says so. The bootstrap results of `DID_M`, `DID_+` and `DID_-` do not change; the
  docs now say that these estimators ignore the state sets. `n_cohorts` now
  counts the cohorts of each set separately in these fits (#1098).
- **`ChaisemartinDHaultfoeuille` "Few comparison groups" warning**: in survey designs, with or
  without `trends_nonparam`, it now counts cohort members that left the panel, whose PSUs carry
  part of the comparison groups' variance; it can fire in more fits. Estimates do not change.

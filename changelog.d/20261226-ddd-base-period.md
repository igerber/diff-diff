### Fixed
- **Staggered `TripleDifference` keeps cohorts on panels with gaps**: the base period is now the last
  observed period before `g - anticipation`, as in `CallawaySantAnna`. It was the label
  `g - 1 - anticipation`, so with a skipped year the cohort treated right after the gap was missing
  from the ATT, and two-yearly data stopped with "No valid group-time effects could be computed".
  Results from panels with gaps should be recomputed. Estimates on panels without gaps are
  unchanged, except under `base_period="universal"` when the panel ends before
  `g - 1 - anticipation` for some cohort. That cohort now has pre-treatment effects and a reference
  period, which are averaged with the effects of other cohorts at the same event times. The ATT
  stays the same.
  A cohort with no observed period before `g - anticipation` is still left out, now with
  one warning that names it and says so, instead of one warning per cell. The warning about the
  first observed period under `base_period="varying"` is gone: no earlier period exists there.
  Fixes #1215.
- **Staggered `TripleDifference(base_period="universal")` lists its reference period again**: each
  cohort's base period is a zero reference cell (`is_reference`, no standard error) in
  `group_time_effects` and in the event study, and `reference_event_times` is filled, as in
  `CallawaySantAnna`. On panels without gaps this only adds
  rows, except with a late cohort as described above.

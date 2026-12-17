### Fixed
- **`ContinuousDiD` keeps the full survey design when it drops treated units with zero
  dose**. The fit drops treated units whose dose is zero (the R convention), and with a
  `survey_design` it used to re-resolve the design on the remaining rows. A dropped unit
  alone in its PSU then left the PSU count, the stratum centering, the FPC and the survey
  degrees of freedom: on a one-stratum census of five one-unit PSUs (`fpc=5`) with one
  zero-dose treated unit, the overall ATT reported SE 0.516, p = 0.004 and 3 df instead
  of SE 0 with 4 df. The dropped units now stay in the variance design with zero weight
  and zero influence (domain estimation), so the SEs, t-statistics, p-values, confidence
  intervals, survey df and `survey_metadata.n_psu` / `n_strata` / `df_survey` come from
  the full design. This covers the overall ATT and ACRT, the dose-response curves, the
  post-fit event study and the survey multiplier bootstrap. Results change only on fits
  that drop zero-dose treated units, and can move either way. Point estimates and the
  weight summaries in `survey_metadata` (which describe the retained units) are
  unchanged, and replicate-weight fits are unchanged.
  - A design with an FPC and no PSU column (stratified or not) whose FPC counted only
    the retained units now raises the existing FPC `ValueError` when the variance is
    computed in a stratum with two or more sampled units, because the dropped units
    are part of the sampled design. A stratum with a single sampled unit is handled by
    `lonely_psu` before the FPC is checked.
  - Refit to get the corrected values. A saved result keeps its stored SEs, and its
    `aggregate("event_study")` keeps using the design it stored.

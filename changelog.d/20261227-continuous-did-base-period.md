### Fixed
- **`ContinuousDiD` keeps cohorts on panels with gaps**: the base period is now the last observed
  period before `g - anticipation`, as in `CallawaySantAnna` and R `did`. It was the label
  `g - 1 - anticipation`, so with a skipped year the cohort treated right after the gap was missing
  from the ATT and the dose curve, and two-yearly data gave a NaN ATT or an error. Results from
  panels with gaps should be recomputed. This changes nothing on panels without gaps, except under
  `base_period="universal"` when `g - 1 - anticipation` falls after the panel ends: the cohort's
  pre-treatment effects are now in `group_time_effects` and, with `anticipation=0`, in the event
  study. Fixes #1210.
- **`ContinuousDiD` names cohorts it cannot estimate**: a cohort with no observed period before
  treatment (and before its anticipation window) still adds no effects, now with a warning that says
  so. Its doses still help place the spline knots.
- **`ContinuousDiD(treatment_type="discrete")` under a survey subpopulation**: a cohort treated after
  the panel ends whose units at some dose level all have zero weight is left out of the event study
  with a warning, for both base periods; under the default one it stopped the whole fit.

### Fixed
- **`ContinuousDiD` dose curves no longer extrapolate past a cohort's doses**: on the spline
  path every cohort's curve was evaluated on the pooled dose grid, so at a dose outside one
  cohort's own doses the aggregate `ATT(d)` and `ACRT(d)` averaged in an extrapolated curve, with
  a finite SE and no warning (two cohorts with doses U(1, 2.4) and U(2.6, 4): `ATT(3.5)` 10.35
  against 11.88, 95% coverage 0). The default dose grid now keeps only the points inside the
  dose range of every cohort that can contribute (one with a post-treatment period and its base
  period in the panel), so multi-cohort fits whose ranges differ lose the outermost
  grid points; when the ranges do not overlap the pooled grid is kept, and each point is NaN when
  it lies outside the range of a cohort that contributes a fitted post-treatment cell. An explicit `dvals` value outside
  some contributing cohort's range returns NaN `ATT(d)`, `ACRT(d)` and NaN inference, with one
  warning. A contributing cohort with a single dose (all units at one dose, after survey
  weights) has no identified slope: its fit set ACRT to 0, which biased the aggregate slope
  (one cohort at dose 1.5 beside one spanning it: `ACRT(1.5)` 0.97 against 2); `ACRT(d)` and
  overall ACRT are now NaN with a warning, and `ATT(d)` is kept where the spline identification
  rule below allows. This includes single-cohort
  single-dose fits, which reported ACRT = 0. More generally, a cohort with too few distinct doses
  for the spline (two doses under the default cubic) left some targets to the solver's choice of
  dropped basis columns (two doses at 1.2 and 2.5 beside a cohort spanning [2.5, 4.2]:
  `ACRT(2.5)` 3.74 with a finite SE against 2); a target its doses do not identify - an `ATT(d)`
  between them, an `ACRT(d)`, the overall ACRT - is now NaN with a warning, in the aggregate and in
  that cohort's `group_time_effects`; when only the slope at each dose is unidentified, overall
  ACRT keeps its estimate and its inference is NaN. The overall ATT and the event study are unchanged
  (on replicate-weight designs a withheld dose no longer lowers the survey degrees of freedom
  they use). See REGISTRY ContinuousDiD Deviation #16. Under `control_group="lowest_dose"`, a `dvals` value at a dose the
  fit models (within rounding of `d_L + 1e-9`) is no longer refused. `plot_dose_response` marks
  a finite estimate the line cannot draw and shows an interval the band cannot draw as a bar (so a
  lone supported dose is visible), and the plotly band no longer shades over a missing interval.
  Fixes #982.

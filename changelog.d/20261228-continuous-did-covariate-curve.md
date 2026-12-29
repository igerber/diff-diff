### Fixed
- **`ContinuousDiD` with `covariates=` reports `ATT(d)` for all treated units, not `ATT(d|d)`**: the
  covariates adjusted only the control trend, and the curve then averaged the units at each dose with that
  dose's own covariates. When the effect varies with a covariate that is related to the dose, that is the
  effect on the units that received the dose, and `ACRT(d)` and the overall ACRT were slopes of the wrong
  curve, with no warning. The curve now comes from a regression among the treated units with a separate
  covariate slope for each dose level or spline term, averaged over the covariates of all treated units,
  under parallel trends and strong parallel trends given the covariates. In a simulation with 300 units the
  overall ACRT's bias goes from +0.315 to +0.003 and the coverage of its 95% interval from 0.09 to 0.96 (discrete
  doses), and from +1.449 to +0.011 and 0.12 to 0.96 (spline). Fixes #1307.
  - **What changes:** `ATT(d)`, `ACRT(d)` and the overall ACRT, with their standard errors, of every fit with
    covariates. The overall ATT, the event study and fits without covariates do not change
    (a seeded bootstrap interval of the overall ATT or the event study can move within simulation noise
    when some cohort has a single treated unit). One exception: where the controls' outcome changes are
    fitted without error (such as controls that never change), they no longer supply the error variance of
    a cohort's single treated unit, and inference that needs it is NaN, with a warning.
  - **More is withheld:** the curve needs every covariate's slope at each dose. A cohort with too few treated
    units for its covariates (about 20 for the default cubic with 4), a category missing at a dose level, or
    treated covariates that are nearly collinear give NaN there, also in the average over cohorts, with a
    warning that says why. Merge rare categories, drop a covariate, use `degree=1`, or leave a small cohort
    out. `rank_deficient_action="error"` raises.
  - **New warning** with discrete doses: when the average treated covariate lies outside the values found
    among a dose's units, `ATT(d)` there extends the linear covariate model beyond the data. The estimates
    are kept.
  - **Label:** `summary()` and the printed results call the overall ATT `ATT_loc` instead of `ATT_glob`, for
    every fit. It averages the effects of the doses units received; with covariates that can differ from the
    average of the dose curve. `results.att`, the `att_glob` column of the group-time table and the numbers
    keep their names and values.
  - **Less precision** when the effect does not vary with the covariates: at 300 units the overall ACRT's
    sampling SD is 10% to 12% larger with discrete doses and 37% to 47% with the default spline.
  - **Less is withheld on the control side:** where the controls do not identify the counterfactual (REGISTRY
    ContinuousDiD Notes 11 and 17), slopes that use no control are now kept, under `reg` and `dr`.

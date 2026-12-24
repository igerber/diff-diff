### Fixed
- **`ContinuousDiD` standard errors for treated units the dose regression fits exactly**: a
  treated unit that is the only one of its cohort at a discrete dose level, or the only one that
  identifies part of the spline, has a zero residual, so its error was missing from the analytical
  and bootstrap SEs of `ATT(d)` and `ACRT(d)` near its dose and of the overall ACRT (a cohort's
  only treated unit was also missing from the overall ATT and event-study SEs). With one such unit
  in a cohort of 40, `ATT(2)` had a mean SE of 0.20 against a sampling SD of 0.63 (95% coverage
  0.43). The SEs now add a model-based plug-in variance for that unit's error, pooled from the
  cell's other treated units or else its controls, each only when it leaves at least 20 residual
  degrees of freedom (homoskedastic errors, scaled by the unit's weight under precision or
  frequency weights; with several post-treatment periods, a bound over them; intervals resting on
  that unit assume its error is close to normal): mean SE 0.73, coverage 0.98. Survey weights and
  strata (with FPC and lonely-PSU handling) enter through the unit's design factor. Where nothing
  estimates the variance, every dose target of the cell (each `ATT(d)`, `ACRT(d)` and the overall
  ACRT) gets NaN inference. Under PSU clustering or
  replicate weights no variance is imputed and the fit warns as before. Fits without such a unit
  are unchanged, bootstrap draws included. See REGISTRY ContinuousDiD Note #14. Part of #980.
- **`ContinuousDiD` covariate SEs with nearly collinear covariates**:
  the influence function inverted the control Gram matrix with a stricter rank cutoff than the
  outcome regression, so for a pair of covariates the regression kept (singular-value ratio between
  about `1e-7` and `1e-5`) the SE was that of a reduced regression, with no warning (0.1768 against
  0.2210 on the issue's panel). The influence function now uses the directions the outcome
  regression kept. This fixes `reg`; under `dr` the shared DRDID score still uses the stricter
  cutoff, so `dr` SEs are only partly corrected, and `CallawaySantAnna` is unchanged. See REGISTRY
  ContinuousDiD Note #5.
  Part of #1006.

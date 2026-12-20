### Fixed
- **`ImputationDiD` and `TwoStageDiD` now drop covariates detected as fully explained by
  unit and time effects among the untreated observations**, instead of returning an
  arbitrary ATT. The typical case is a fixed unit trait that changes once the unit is
  treated. Such a covariate demeans to rounding noise; both estimators fitted a very
  large coefficient to that noise and applied it to the treated observations, with no
  warning, and `rank_deficient_action="error"` did not raise. On ten simulated panels
  with a true effect of 2, the ATT ranged from -2,094 to 11,350. The covariate is now
  dropped with a warning, `"error"` raises, and the results equal a fit without it. This
  is the guard the library's other fixed-effects estimators already apply. Estimates
  with ordinary covariates are unchanged.
  - The estimate is not adjusted for a post-treatment change in a dropped covariate.
  - The check has scaling limits. A covariate whose untreated values are below about 1e-8
    can still escape it, with no warning and no error; rescale such a covariate. One whose
    variation is below 1e-10 of its size is dropped, with the warning; if a common offset
    makes it large, subtract the mean to keep it.

### Fixed
- **ImputationDiD and TwoStageDiD: standard errors with a covariate that barely changes within
  units compared with its level.** From a level of about `1e6` times that variation, such as a
  population in persons that changes by a few persons, the standard errors were wrong in either
  direction, without a warning when the level differed between units. The same happened with a
  level that differs between periods, and in the multiplier bootstrap. The variance
  designs now hold the covariates net of their unit and period effects. Estimates do not change, and
  other standard errors change only by rounding. Fixes #1391.

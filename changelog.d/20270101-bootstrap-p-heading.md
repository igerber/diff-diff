### Fixed
- **`summary()` labels bootstrap p-values `Boot. p`**: after a fit with `n_bootstrap > 0`, the tables of
  `CallawaySantAnna`, `ContinuousDiD`, `EfficientDiD`, `ImputationDiD`, `SunAbraham`, `TwoStageDiD` and
  staggered `TripleDifference` printed the percentile bootstrap p-value under `P>|t|`, although it does
  not come from the t-statistic. Only the heading changes. Fixes #1476.

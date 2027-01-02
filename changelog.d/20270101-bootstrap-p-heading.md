### Fixed
- **`summary()` labels bootstrap p-values `Boot. p`**: after a fit with `n_bootstrap > 0`, the tables of
  `CallawaySantAnna`, `ContinuousDiD`, `EfficientDiD`, `ImputationDiD`, `SunAbraham`, `TwoStageDiD` and
  staggered `TripleDifference` printed the percentile bootstrap p-value under `P>|t|`, although it does
  not come from the t-statistic. In the event-study table of `ImputationDiD(pretrends=True)` the heading is
  `p-value` and a line below says which rows are bootstrapped: the leads are not. Numbers do not change. (#1476)

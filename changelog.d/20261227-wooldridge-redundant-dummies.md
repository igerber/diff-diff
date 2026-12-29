### Fixed
- **`WooldridgeDiD` on a very small panel with redundant covariates**: with dummies for every level of a
  category, the default fit could stop with "Fewer observations than parameters". The redundant covariate
  columns are now left out with a warning, as the `classical`, `hc2` and `hc2_bm` fits already do.

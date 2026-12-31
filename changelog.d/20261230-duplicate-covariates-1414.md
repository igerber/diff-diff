### Fixed
- **Duplicate covariate names are refused at entry across all estimators (IC-28).**
  Passing the same column name twice in `covariates` previously crashed
  `ImputationDiD` and `TwoStageDiD` with NumPy's opaque
  `"object too deep for desired array"` error, crashed
  `ChaisemartinDHaultfoeuille` with a `TypeError`, silently changed the ATT in
  `EfficientDiD`, and behaved inconsistently across other estimators. The shared
  input boundary (`diff_diff._input_boundary.check_inputs`) now refuses repeated
  column names within `covariates` (and within each of `WooldridgeDiD`'s
  `exovar`, `xtvar` and `xgvar` arguments) with a clear `ValueError` naming the
  estimator and duplicated column(s), documented as IC-28 in
  `docs/input-contract.md`. This includes `CallawaySantAnna`, `SunAbraham` and
  `WooldridgeDiD`, which used a repeated name once before. Fixes #1414.

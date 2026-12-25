### Fixed
- **`ContinuousDiD` with covariates no longer reports targets the controls do not identify**: when
  a covariate is collinear among the controls only (constant among them while treated units take
  other values, or a category no control has), treated units whose covariates leave the span of the
  controls' covariates got a counterfactual that depended on how the covariates were written. In
  issue #1004's example the overall ATT was 1.57 against a true 2.47, identical under `x`, `x + 2`
  and `3x`, with only the generic rank warning. Those units are now found exactly (integer
  arithmetic on the covariates as given), and the targets their counterfactual moves are withheld
  by fixed rules decided from the exact shifts, dose levels and counts: a withheld estimate is NaN
  with NaN inference, and a target whose influence function only moves keeps its estimate with NaN
  inference (a shift common to every treated unit withholds the levels and keeps the slopes, except
  the lowest dose's `ACRT(d)` and the overall ACRT on the discrete path, which are measured from the
  fixed zero-dose baseline; on the spline path any other shift withholds the curve). Kept targets do not depend on which
  counterfactual the solver picked: on the discrete path they are formed exactly from level means,
  and on the spline path the arbitrary part of the counterfactual is taken out exactly. Under `estimation_method="dr"` the propensity
  model has no overlap there, so the cell is withheld whole and the propensity model is not fitted.
  Aggregates, event-study bins and `group_time_effects` follow the cells, and one warning names the
  cells and covariates. Fits whose control design has full rank are unchanged. Nearly collinear
  covariates are not covered yet. See REGISTRY ContinuousDiD Note #17. Part of #1004.

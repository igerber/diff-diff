### Added
- **`ChainedDiD`, `TripleDifference` and `LWDiD` warn about poor overlap**: one warning names the
  estimates (for `TripleDifference` the comparisons) in which at least half of the treated units have a
  covariate value outside the range of the comparison units, as `CallawaySantAnna` does. It applies to
  `ChainedDiD` with covariates and to `ipw` and `dr` in the other two. Estimates do not change (#1478).

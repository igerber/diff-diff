### Fixed
- With `base_period="universal"`, `CallawaySantAnna`, `DMLDiD`, staggered
  `TripleDifference` and `ContinuousDiD` no longer warn about zero bootstrap
  standard errors for reference rows. Estimated effects still trigger the
  warning when their bootstrap standard error is zero or non-finite.

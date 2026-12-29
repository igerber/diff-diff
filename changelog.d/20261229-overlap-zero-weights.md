### Fixed
- **Propensity score overlap warnings no longer count rows of weight zero**: with a survey design,
  `TripleDifference` (both designs), `DMLDiD` and `EfficientDiD` counted every row, so covariate
  values outside the subpopulation (a missing-value code of `-999`, for example) could set off the
  warning although the overlap was good, and many ordinary rows of weight zero could hide a poor
  one in the 2x2x2 `TripleDifference`. The counts, and `n_clipped_ps` in the `DMLDiD` diagnostics,
  now use the rows of positive weight, as `CallawaySantAnna` does. Estimates and standard errors
  are unchanged (#1306).

### Fixed
- **`trim_weights` leaves zero-weight rows out of the analysis**: `lower=` raised zero weights to the
  floor, so rows outside a `SurveyDesign.subpopulation()` domain counted in the estimate again, and
  `quantile=` counted the zeros, so the cap came out too low. Zero weights now stay zero, and the
  quantile is taken over the nonzero weights.

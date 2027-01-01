### Fixed
- **EfficientDiD weighted covariance is now scale-invariant.** `_sample_cov` and
  `_sample_cov_cols` now use the reliability-weight denominator
  `1 - sum(wn^2)` (with `wn = w / sum(w)`) instead of `sum(w) - 1`, so
  replicate-weight designs whose weights sum to 1 or less no longer collapse
  Omega* to zeros (#1487).

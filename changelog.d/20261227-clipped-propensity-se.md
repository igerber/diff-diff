### Fixed
- **`CallawaySantAnna` and `TripleDifference` standard errors with `"ipw"` or `"dr"` where `pscore_trim`
  clips fitted propensities**: the influence functions treated the clipped propensities as the fitted
  ones. The standard error was too small in some data and too large in other data. The propensity part of
  the influence function now follows the clipped weights, also for repeated cross-sections (#1265).
  - The change is usually a few percent. It is large where many units are clipped: with 20 of 4,000
    units treated at one covariate value, 0.032 became 0.056 (bootstrap: 0.057).
  - Effects do not change, except in the staggered `TripleDifference` design where a cell has several
    comparison groups: their weights are built from the influence functions. The standard error of
    such a cell still holds these weights fixed, as in R.
  - Fits in which nothing is clipped are not affected (for a `pscore_trim` of at least `1e-10`).

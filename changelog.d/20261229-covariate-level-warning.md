### Changed
- **One warning for covariates that lie very far from zero**: every estimator that adjusts for
  covariates now warns when the mean of a covariate is more than 100,000 of its
  standard deviations from zero. Rounding then hides the variation of the covariate, and estimates
  and standard errors can be wrong; so far some fits said nothing. Each call names every such
  covariate once, with the remedy: subtract a constant from it and pass the result as a new column. It also appears with
  `rank_deficient_action="silent"`. `SyntheticControl`, which works with differences between the units' predictors, does not need
  it. No estimate changes. The rule is IC-27 in `docs/input-contract.md`. Fixes #1064.

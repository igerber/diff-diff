### Fixed
- **`ContinuousDiD` covariate-adjusted standard errors are invariant to constant
  covariate shifts**: `_fit_covariate_adjustment` now centers covariates at the
  control mean (and centers the full-cell propensity design at its mean) so
  large covariate offsets no longer push the uncentered Gram condition check
  past `_rank_guarded_inv`'s threshold or inflate the logit intercept for `reg`
  and `dr`.

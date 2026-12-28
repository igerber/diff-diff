### Fixed
- Survey-weighted propensity fits (`solve_logit`): a zero-weight row with a very
  large covariate value no longer makes a column look dependent and change the
  ATT and standard error.

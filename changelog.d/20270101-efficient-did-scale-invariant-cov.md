### Fixed
- **`EfficientDiD` with survey weights and no covariates: the result no longer depends on the unit
  of the weights.**
  When the weights of a cohort or of the comparison group summed to 1 or less, the fit dropped its
  covariances and no longer used the efficient combination of comparisons. That happened with
  replicate weights that are shares, and with any sampling weights when a cohort was small or had
  low weights. The covariances now use a divisor that does not depend on the unit. Estimates and
  standard errors without covariates can change slightly when the weights differ within a cohort. For
  frequency weights the divisor of these covariances is unchanged. (#1487)

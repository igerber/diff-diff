### Fixed
- **`WooldridgeDiD(method="logit")` no longer returns an estimate from a fit that did not converge**
  (#1415). On small panels with skewed covariates the solver could overshoot the maximum in every
  step, and the last step was reported as the ATT with a warning: -0.257 in the reported example,
  where the maximum-likelihood fit gives 0.123. Such a fit is now repeated with step halving, which
  reaches the maximum there; if it still does not converge, `fit()` raises `ValueError`, as with
  `method="poisson"`. Fits that converged before are unchanged.

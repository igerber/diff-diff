### Fixed
- **`FitLedger` records per-coefficient p-values and confidence intervals for `LinearRegression` fits.**
  `result["coefficients"]` now includes `p_value`, `conf_int_lower`, and `conf_int_upper` alongside
  `estimate` and `se` for the first 200 coefficients, resolving degrees of freedom with the same
  rules as `LinearRegression.get_inference()` without emitting duplicate warnings.

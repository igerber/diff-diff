### Fixed
- **`vcov_type="classical"` no longer stops a fit that has as many parameters as rows**:
  `WooldridgeDiD` raised `ZeroDivisionError` on such a small panel. It now returns the estimate
  with NaN standard errors, p-values and intervals, as the other variance types do. Fixes #1484.

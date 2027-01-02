### Fixed
- **Survey subpopulations with as many observations as parameters**: `solve_logit` and `solve_poisson`,
  and so `WooldridgeDiD(method="logit")` and `method="poisson"`, no longer refuse such a fit when some
  weights are zero. It now runs as it does with those rows left out of the data. A logit with outcomes
  that are all 0 or 1 is still refused. Fixes #1475.

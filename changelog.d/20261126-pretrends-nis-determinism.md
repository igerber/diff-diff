### Fixed
- **`PreTrendsPower` NIS determinism and `power_adequate`**: the NIS box
  integration (`scipy.stats.multivariate_normal.cdf`) is seeded on SciPy >= 1.15,
  so repeated NIS power and MDV calls return identical values.
  `PreTrendsPowerResults.power_adequate` now compares the violation with the
  MDV (`abs(violation_magnitude) >= mdv`), which agrees with `power >=
  target_power` but does not depend on the integration error: a default fit,
  evaluated at the MDV, previously reported adequate or inadequate power at
  random (and still could on SciPy 1.10 to 1.14 with a tolerance alone).

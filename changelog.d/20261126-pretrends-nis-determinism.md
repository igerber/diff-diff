### Fixed
- **`PreTrendsPower` NIS determinism and `power_adequate`**: the NIS box
  integration (`scipy.stats.multivariate_normal.cdf`) is seeded on SciPy >= 1.16,
  so repeated NIS power and MDV calls return identical values. A default fit,
  evaluated at the MDV, previously reported adequate or inadequate power at
  random: `PreTrendsPowerResults.power_adequate` now also counts a power less
  than `1e-3` below the target as adequate when the tested violation is at
  least the MDV, which holds on every SciPy release.

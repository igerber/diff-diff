### Fixed
- **`PreTrendsPower` NIS determinism and `power_adequate`**: the NIS box
  integration (`scipy.stats.multivariate_normal.cdf`) is seeded on SciPy >= 1.16,
  so repeated NIS power and MDV calls return identical values. A default fit,
  evaluated at the MDV, previously reported adequate or inadequate power at
  random: `PreTrendsPowerResults.power_adequate` now also counts a power less
  than `1e-3` below the target as adequate when the tested violation is at
  least the MDV, which holds on every SciPy release.
- **`PreTrendsPower(pretest_form="wald")` MDV for a target at or below
  `alpha`**: now `0` (the test rejects with probability `alpha` under no
  violation); it was a meaningless positive value, and the summary reported
  power above the target as "below target".

### Fixed
- **`PreTrendsPower` NIS determinism and `power_adequate`**: the NIS box
  integration (`scipy.stats.multivariate_normal.cdf`) is seeded on SciPy >= 1.16,
  so repeated NIS power and MDV calls return identical values. A default fit,
  evaluated at the MDV, previously reported adequate or inadequate power at
  random: `PreTrendsPowerResults.power_adequate` now also counts an NIS power
  at most `1e-3` below the target as adequate when the tested violation is at
  least the MDV, so a default NIS fit with a finite MDV is adequate on every
  SciPy release. Wald keeps the direct comparison.
- **`PreTrendsPower` NIS MDV in large or tiny outcome units**: the NIS MDV
  search now runs in standard-error units. It doubled the violation magnitude
  itself up to an absolute cap of 1000, so an outcome in large units reported an
  infinite MDV (a TWFE event study with MDV 0.868 reported `inf` once the outcome
  was multiplied by `1e5`, and the default fit then reported 35% power), and its
  absolute root tolerance made the MDV inexact in tiny units (79.91% power at the
  reported MDV after multiplying by `9e-11`). The automatic `power_curve` grid no
  longer stops at an absolute ceiling of 100. Each magnitude is integrated once,
  so on SciPy < 1.16 the search no longer returns `inf` or its bracket end when
  two evaluations of the same magnitude disagree.

### Fixed
- **EfficientDiD: the two cutoffs in the efficient weights are now relative to the size of the
  outcome** (part of #1218). They were fixed numbers, so an outcome in small units, such as a
  rare-event rate per person, or in very large ones (noise with a standard deviation below about
  1e-4 or above about 1e7) got uniform instead of efficient weights, without a warning when
  covariates were used. In one example the ATT was 0.640 (SE 0.109) per person and 0.618
  (SE 0.093) per 100,000, both in the latter unit; it is now 0.618 (SE 0.093) in both. The
  Hausman pretest changed with the units for the same reason.
  - An outcome without noise still gets uniform weights, with the same warning, and can still
    report a standard error at rounding level.
  - With `omega_ridge=0`, moments that cancel exactly get uniform weights. Rounding could give
    weights in the thousands and a standard error far too large, without a warning when
    covariates were used.
  - With `covariates=`, a unit far from the comparison units in covariate space can get
    slightly different weights than before; with `omega_ridge=0` its kernel weights could make up
    a covariance.

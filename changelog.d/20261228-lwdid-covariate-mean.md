### Behavioral Changes
- **`LWDiD(estimation_method="reg")` with covariates: standard errors include the uncertainty of the
  treated units' covariate mean** (#1202): the ATT is evaluated at the covariate mean of the treated units, and the standard
  error treated that mean as known, which is usually too small when the effect depends on the
  covariates. In a simulation with 200 units and an effect that rises by 1 per
  standard deviation of the covariate, the 95% interval covered the true ATT in 75% of samples; it now
  does in 96%. This holds for `"hc1"` (the default), `"hc2"`, `"hc3"` and `cluster=`, with common and
  staggered timing, for every cell, event time, cohort, the overall effect and the simultaneous
  bands, and for the treatment row and column of `vcov`. Estimates do not change, and neither do fits
  without covariates or with too few units per side for treatment-covariate interactions.
  - A panel without noise whose effect depends on the covariates now has a standard error for the
    affected effects; it was NaN. Staggered averages stay NaN when one of their cells has no variance.
  - `vcov_type="classical"` is unchanged: it takes the covariates of the sample as fixed. The
    documentation now says so, and which of its intervals are exact.
  - `LWDiDResults.wild_cluster_bootstrap()` holds the covariates fixed too. Its result is unchanged, and
    it now warns when the fit has treatment-covariate interactions. The cluster bootstrap of a
    common-timing fit (`cluster=` with `n_bootstrap`) includes the variation.

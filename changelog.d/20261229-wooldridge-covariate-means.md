### Behavioral Changes
- **`WooldridgeDiD` with covariates: standard errors include the sampling error of the covariate
  means** (#1186): an ATT(g,t) is an average over the covariate values of its cell, and the
  standard error took those values as given, which is too small when the effect varies with the
  covariates. In a simulation with 1,000 units and an effect that rises by 1 per standard deviation
  of the covariate, the 95% interval of the overall ATT covered the true effect in 88% of samples;
  it now does in 94%. This holds for `method="ols"`, `"logit"` and `"poisson"`, for every cell, the
  overall ATT and the group, calendar and event-study aggregates, and for the multiplier bootstrap
  of the overall ATT in OLS fits.
  - Aggregates still take the realized cell weights as given: the sampling error of the cohort sizes
    is not included (#1117).
  - Standard errors of fits with covariates change, usually upward, and no longer equal those of
    R's `etwfe` 0.6.2, which takes the covariates as given. Estimates do not change, and neither do fits
    without covariates, fits with `vcov_type="classical"`, or OLS fits with `demean_covariates=False`,
    which evaluate the effects at covariate values of 0.
  - `vcov_type="hc2"`, `vcov_type="conley"`, `cluster=False` and survey designs without a `psu`
    include the term too, but their standard errors can still be too small for averages over cells.
  - In OLS fits whose data identify the ATT of a cell but not how the effect varies with the
    covariates (many categories on few units, for example), the ATT is kept, and the inference of
    the cell and of the averages that include it is NaN, with a warning.
  - A panel without noise whose effect varies with the covariates now has a standard error; it was
    NaN.
  - An average over cells whose variance is 0 up to rounding, because the effects of each unit cancel
    over time in a panel without noise, has SE NaN with a warning. In fits without covariates it could
    be a tiny number with a p-value of 0, or 0 without a warning. This holds for analytical standard
    errors; those of the multiplier bootstrap are not checked for it.
  - `vcov_type="conley"`: a cell or average whose variance is negative, which a Conley kernel can give,
    has SE NaN, with a warning from `fit()` or `aggregate()`; it was 0. This also holds for fits
    without covariates.
  - `method="ols"`: a warning says when covariates are so nearly collinear that the regression leaves
    out a direction of the design, or is within 1% of doing so. The standard errors leave out the same
    direction, except within that 1%, where they can differ from the regression. Those of
    `vcov_type="classical"` and of fits with `demean_covariates=False` do not change and may not match
    the estimates in such a fit.
### Fixed
- **`simulate_sample_size()` counts a simulated fit without inference as a non-rejection** if one side of
  the comparison is a single cluster or unit, the slopes of the covariates are not identified, or a Conley
  variance is negative. It left such fits out, so a size at which 8 of 10 fits gave no p-value and 2
  rejected had a power of 100%, and the search could return a sample that is too small. `simulate_power()`
  leaves them out of `power` and counts them in `n_simulation_failures`.
### Fixed
- **Conley standard errors: the warning about a negative eigenvalue does not depend on the units of the
  outcome or of a regressor**: the cutoff was a fixed `-1e-12`, so an outcome in small units, such as
  a rate per person, could silence it, and one in large units could set it off by rounding. It is now `-1e-12` of the
  largest eigenvalue, with the score columns scaled to length 1, for every estimator with
  `vcov_type="conley"`. No standard error changes.

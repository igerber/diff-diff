### Documentation
- **Methodology notes corrected against the papers** (no estimate changes):
  - `WooldridgeDiD`: parallel trends with time-varying covariates hold conditional on the covariate
    in the same period, as in Wooldridge (2025), not on its whole path (on the link scale for logit
    and Poisson fits). The paper review now lists the covariate itself in Eq. 5.3, and no longer
    says that the default regression gives Callaway and Sant'Anna's regression-adjustment
    estimates: the paper ties those to the regression with leads and never-treated controls. (#1410)
  - `ContinuousDiD`: the citations follow the current version of the paper (arXiv v8), and the
    notes say that averaging the dose curve with fixed cohort shares is the choice of this library
    and of `contdid`, not a target the paper defines. (#1440)
  - `CallawaySantAnna`, `DMLDiD` and staggered `TripleDifference` with survey weights only: the
    notes said that the analytical overall, event-study and group standard errors use the
    design-based variance. They use it with strata, PSUs or an fpc. With weights only the variance
    leaves out the factor `n/(n-1)`, as in R's `did`. Declare the unit as the PSU to include it.

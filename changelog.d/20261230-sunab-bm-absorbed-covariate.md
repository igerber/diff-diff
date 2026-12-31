### Fixed
- **`SunAbraham(vcov_type="hc2_bm")` keeps its p-values when the fixed effects absorb a covariate**
  (#1422). With a covariate such as age, which the unit and time effects already contain, the fit
  left out one redundant column, but the Bell-McCaffrey degrees of freedom were still computed on the
  design with it. The p-value and confidence interval of the overall ATT and of the event-study effects were
  NaN; they are now those of the fit without the covariate. Estimates and standard errors are
  unchanged.

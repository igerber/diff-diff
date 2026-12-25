### Behavioral Changes

- **Survey-weighted `WooldridgeDiD` fits average the cohort-time effects by survey weight**: the overall ATT and the group, calendar and event-study effects averaged the cells by their number of observations, although the cell effects come from a survey-weighted fit. They now weight each cell by the total survey weight of its observations, for OLS, logit and Poisson fits, and the standard errors follow. In an example with a survey-weighted effect of 4.79, the overall ATT was 3.67 and is now 4.79, which is also what `CallawaySantAnna` reports. Estimates change in fits where both the effects and the average weights differ between cells; standard errors also change when only the average weights differ. Cell effects, fits without `survey_design=` and designs without weights are unchanged. Survey results pickled by an earlier version keep their old weights. (#1053)

### Fixed

- The estimand text of `BusinessReport` and `DiagnosticReport` for `WooldridgeDiD` results names the weights behind the reported overall ATT. After `aggregate("simple", weights="cohort_share")` it still named observation counts.

### Fixed
- **`LPDiD` with `survey_design=` keeps PSUs that have no row at a horizon** (#1465). The design was
  built again from the rows of each horizon, so in an unbalanced panel a stratum could be left with one
  PSU, and its variance was missing from the standard error (0.356 instead of 0.497 in the example of
  the issue). Strata, PSU counts, FPC, lonely-PSU rule and degrees of freedom now come from the whole
  panel, as with `SurveyDesign.subpopulation()`. Estimates do not change, and neither do fits in which
  every PSU has a row at every horizon. With `cluster=False` and no PSU column,
  each row is still its own PSU and the design is the one of the rows used.
- **`LPDiD` with `survey_design=` withholds standard errors that are only rounding error**, as the
  other estimators do. On outcomes without noise it could report a p-value near 0 for an effect of
  zero. The standard error, p-value and interval are now NaN, with a warning. Fits without a survey
  design are not covered yet (#1080).

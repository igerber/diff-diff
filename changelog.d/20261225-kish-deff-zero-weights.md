### Fixed
- **Survey summaries**: the Kish design effect ("Kish DEFF (weights)",
  `survey_metadata.design_effect`) no longer counts rows with zero weight.
  Fits on a `SurveyDesign.subpopulation()` design, or with units whose outcome
  is missing, overstated it. Estimates, standard errors and the effective
  sample size do not change (#1101).
- **Survey summaries**: weights around 1e150 no longer give an infinite design
  effect or an `OverflowError` (#1149).

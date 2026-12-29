### Fixed
- **LPDiD with `SurveyDesign.subpopulation()`**: removed the `_`-prefix and
  `horizon` name refusal on `survey_design` columns in `LPDiD.fit`, since
  internal working columns already avoid all `data` columns via
  `_working_names`, so `_subpop_weight` from `SurveyDesign.subpopulation()`
  is accepted directly (#1304).

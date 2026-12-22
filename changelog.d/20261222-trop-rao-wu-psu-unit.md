### Fixed

- The `TROP` Rao-Wu survey bootstrap (both methods) no longer raises `KeyError` when a survey field names the unit column, such as `SurveyDesign(psu="unit")` with `unit="unit"`; it gives the fit of a separate column with the same labels.

### Fixed
- **Frequency-weight effective sample size and weighting DEFF**: For
  `weight_type="fweight"`, `compute_survey_metadata()` now reports
  `effective_n = sum(w)` and `design_effect = 1.0`, `aggregate_survey()`
  reports `cell_n_eff = sum(w)`, and `compute_deff_diagnostics()` uses
  `sum(w)` as the sample size instead of the stored row count, matching
  the same data written out as individual rows (#1491).

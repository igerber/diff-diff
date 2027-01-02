### Fixed
- **Effective sample size with frequency weights**: for `weight_type="fweight"`,
  `survey_metadata` now reports `effective_n = sum(w)` and `design_effect = 1.0`, and
  `aggregate_survey()` reports `cell_n_eff = sum(w)`, as for the same data written out as
  individual rows. `compute_deff_diagnostics()` uses `sum(w)` as the sample size instead of
  the number of stored rows (#1491).

### Fixed
- **`CallawaySantAnna` and `DMLDiD` with `base_period="universal"`:** reference rows
  report the treated observations at the reference period in `n_treated`, not the cohort
  total over all waves or the sum of survey weights. Estimates are unchanged.

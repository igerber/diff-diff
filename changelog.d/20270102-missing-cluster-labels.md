### Fixed
- **`ImputationDiD` and `TwoStageDiD` refuse missing cluster labels**: with missing values in the
  `cluster=` column, for example after a left join that did not match every unit, both gave a wrong
  standard error without a warning, with and without `n_bootstrap`. They now raise a `ValueError`, as
  the other estimators do, also when the label is missing only on rows that do not enter the fit.
  Complete the column or drop those rows before the fit. A `psu` in the survey design still
  replaces `cluster=`, whose labels are then not checked. (#1525)

### Fixed
- **`ImputationDiD` and `TwoStageDiD`: `balance_e` no longer balances on a cohort without an untreated
  period**, which made every event-study effect NaN. For `ImputationDiD` that is a cohort treated from the
  first period on. `TwoStageDiD` drops those before the fit, but was affected with `anticipation`, when the
  units enter the data at adoption, and in survey fits whose first period has only rows of weight zero.
  Fixes #1224.

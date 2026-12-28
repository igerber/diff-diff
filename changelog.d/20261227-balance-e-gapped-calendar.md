### Fixed
- `ImputationDiD` and `TwoStageDiD`: `aggregate("event_study", balance_e=...)`
  no longer returns only the reference row when periods are two apart. A cohort
  has to be observed at the event times that occur in the data, not at every
  integer. Results do not change where some cohort is observed at every integer
  event time in the window.

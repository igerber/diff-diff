### Fixed
- **`balance_e` no longer drops a cohort because a year was not surveyed**: on `CallawaySantAnna`,
  `EfficientDiD`, `DMLDiD` and staggered `TripleDifference` results,
  `aggregate("event_study", balance_e=k)` kept a cohort only if it had an estimate exactly `k`
  after treatment. If nobody was surveyed in that year, the cohort was left out at every event time,
  without a warning, and on a two-yearly panel all of them could be. Such a cohort now stays if the
  year is not after the last period with an estimate, as in Callaway and Sant'Anna (2021, Eq. 3.5) and in R's `did`.
  A cohort whose estimate in a surveyed year is missing is still left out. Fixes #1438.

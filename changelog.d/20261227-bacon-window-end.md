### Fixed
- **BaconDecomposition: comparison windows now start and end in a period of the data.** For
  "earlier vs later" comparisons, `time_end` was the later cohort's first treatment period minus 1,
  a year without data when periods are more than one apart: 2005 for waves in 2000, 2002, 2004 and
  2006. It is now the last period before that cohort is treated (2004). For "later vs earlier"
  comparisons, `time_start` was the earlier cohort's treatment year even when that year has no data
  (treated in 2003, between two waves); it is now the first period from then on (2004). Estimates
  and weights do not change.

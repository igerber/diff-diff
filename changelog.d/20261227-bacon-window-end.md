### Fixed
- **BaconDecomposition: the window of an "earlier vs later" comparison now ends in a period of
  the data.** `time_end` was the later cohort's first treatment period minus 1, a year without
  data when periods are more than one apart: 2005 for waves in 2000, 2002, 2004 and 2006. It is
  now the last period before that cohort is treated (2004). Estimates and weights do not change.

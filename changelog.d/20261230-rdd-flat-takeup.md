### Fixed
- Fuzzy `RegressionDiscontinuity` no longer reports a huge effect (about `1e15`,
  often with a tiny p-value) when everyone inside the bandwidth has the same
  take-up, for example when all are treated. The conventional first-stage jump is
  now exactly zero, the estimates are not finite and a warning says why.

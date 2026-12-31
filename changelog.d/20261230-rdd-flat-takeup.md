### Fixed
- Fuzzy `RegressionDiscontinuity` no longer reports a huge effect (about `1e15`,
  often with a tiny p-value) when everyone inside the bandwidth has the same
  take-up, for example when all are treated. The conventional first-stage jump is
  now exactly zero, the estimates are not finite and a warning says why.
- Fuzzy `RegressionDiscontinuity` without covariates no longer reports a first-stage p-value of 0 from a
  standard error that is only rounding error, when take-up is a fixed share on each
  side of the cutoff (for example 0.3 and 0.7). The first-stage inference is now NaN.
  The weak-first-stage warning also covers a jump that is only rounding error.

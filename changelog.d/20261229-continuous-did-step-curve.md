### Fixed
- **`ContinuousDiD(degree=0)` with an interior knot no longer reports a slope of
  0 with a standard error of 0.** The fit is a step curve, which has no slope
  where it jumps, so `ACRT(d)` and the overall ACRT are now NaN and a warning
  says why. `ATT(d)` and the overall ATT do not change. Fixes #1266.

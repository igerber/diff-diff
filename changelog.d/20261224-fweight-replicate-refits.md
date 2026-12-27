### Fixed
- **Replicate-weight standard errors with `weight_type="fweight"`** are no longer
  NaN in `DifferenceInDifferences`, `TwoWayFixedEffects` and `SunAbraham`: the
  replicate refits no longer refuse the rescaled weights for not being
  whole-number counts (#1029). Still NaN, for every weight type:
  `DifferenceInDifferences(...).fit(fixed_effects=...)` when each replicate leaves
  out all rows of a fixed-effect level (#1165); use `absorb=` there.
- **`SunAbraham` replicate-weight variance** now drops a replicate that cannot
  separate an effect from a covariate, as the bootstrap does. Its estimate of a
  different effect used to enter the standard error (#1031).
- **`SunAbraham(cluster=...)` with replicate weights** no longer discards a
  replicate that holds only one of the clusters. The replicate standard error does
  not use the clusters, and the discarded replicate made it too small.
- **Replicate-weight fits**: the warning about failed replicates now says that the
  standard error can be far too small when a failed replicate left out the only PSU
  on one side of the comparison (#1133).

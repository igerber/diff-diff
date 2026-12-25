### Fixed
- **Replicate-weight standard errors with `weight_type="fweight"`** are no longer
  NaN in `DifferenceInDifferences`, `TwoWayFixedEffects` and `SunAbraham`. The
  replicate refits treated the rescaled weights as whole-number counts and
  refused them (#1029).
- **`SunAbraham` replicate-weight variance** now drops a replicate that cannot
  separate an effect from a covariate, as the bootstrap does. Its estimate of a
  different effect used to enter the standard error (#1031).

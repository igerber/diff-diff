### Fixed
- **`PreTrendsPower` refuses an event study whose survey degrees of freedom are
  undefined and whose p-values are all NaN.** With replicate weights of rank one
  every p-value of the event study is NaN, but its standard errors were still read
  and gave a finite, meaningless minimum detectable violation. It now raises a
  `ValueError` that names the reason, for `CallawaySantAnna`, `DMLDiD`,
  `SunAbraham` and `TwoWayFixedEffects` event studies. Fits with finite p-values
  are still read: bootstrap fits, and `SunAbraham` and `TwoWayFixedEffects` fits
  with one PSU per stratum, whose p-values come from a t(1) or normal
  distribution. Fixes #1086.

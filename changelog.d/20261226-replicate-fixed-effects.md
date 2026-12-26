### Fixed
- **`DifferenceInDifferences(fixed_effects=)` with replicate weights: standard error when a replicate leaves
  out a fixed-effect level**: such a replicate was discarded because the dummy of the missing level has no
  coefficient, although the treatment effect is identified. With unit effects and a delete-one jackknife
  every replicate was discarded and the standard error was NaN. A replicate now counts when it identifies the
  treatment effect, so the result matches `absorb=`: in the example of the issue the SE goes from NaN to
  0.5115. When only some replicates were discarded, the standard error and the degrees of freedom now use
  them as well. The same rule applies, without `absorb=`, to a covariate that takes at most two values in
  a replicate which does not identify it, and to the `TwoWayFixedEffects` event study with `spec="pooled"`. Estimates do not change, nor does any
  result for which every replicate identified every coefficient. A replicate that does not identify the
  treatment effect is still discarded with a warning. In `vcov`, a coefficient other than the effects that a
  counted replicate does not identify has NaN entries. Fixes #1165.

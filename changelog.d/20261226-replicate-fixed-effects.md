### Fixed
- **`DifferenceInDifferences(fixed_effects=)` with replicate weights: standard error when a replicate leaves
  out a fixed-effect level**: such a replicate was discarded because the dummy of the missing level has no
  coefficient, although the treatment effect is identified. With unit effects and a delete-one jackknife
  every replicate was discarded and the standard error was NaN. A replicate now counts when it identifies the
  treatment effect, so the result matches `absorb=`: in the example of the issue the SE goes from NaN to
  0.5115. When only some replicates were discarded, the standard error and the degrees of freedom now use
  them as well. The same rule applies, without `absorb=`, to a covariate that
  a replicate does not identify, and to the `TwoWayFixedEffects` event study with `spec="pooled"`. Estimates do not change, nor does any
  result for which every replicate identified every coefficient. A replicate that loses the
  treatment effect is still discarded with a warning. This does not cover an effect that the full sample
  does not identify either, because a covariate duplicates it: as before, the covariate is dropped with
  the rank warning (none under `rank_deficient_action="silent"`) and a standard error is reported. In `vcov`, a coefficient other than the effects that a
  counted replicate does not identify has NaN entries. Fixes #1165.

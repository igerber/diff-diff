### Fixed
- **`DifferenceInDifferences` and `TwoWayFixedEffects` no longer report a treatment effect that a
  covariate duplicates**: with a covariate equal to treated x post, or to a combination that contains
  it, the fit dropped the covariate and reported the sum of both effects as the treatment effect, with
  a standard error and p-value. `TwoWayFixedEffects` even warned that "the treatment effect is still
  identified", and `rank_deficient_action="silent"` said nothing. `DifferenceInDifferences` now returns
  NaN for the effect and its inference, with a warning that says so (none under `"silent"`), and
  `TwoWayFixedEffects` raises `ValueError`, as both already did when the solver happened to drop the
  treatment column instead. In event-study mode the affected periods are NaN. This includes replicate
  weights, the wild cluster bootstrap and, in an event study, a linear trend of the treated group as a
  covariate. Results change from numbers to NaN or an error on such data only: a dropped covariate
  that does not involve the treatment leaves the results as they were. Remove the covariate that
  duplicates the treatment to get the earlier number, which is the sum of both effects. Fixes #1241.

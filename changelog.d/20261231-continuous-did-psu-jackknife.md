### Fixed
- **`ContinuousDiD`: standard errors of the overall ATT and the event study under strata, `fpc`, PSUs and replicate
  weights are no longer too small when few PSUs carry the treated or the control units.** They now come from a
  delete-one-PSU jackknife (with replicate weights, from the estimates computed again in each replicate). With 16 of
  20 treated units in one PSU the analytical 95% interval of the overall ATT covered the true value 72% of the time, now
  95%; with two sites that both hold treated and control units, 55%, now 100% (the interval is wide). In ordinary designs the change is
  small, and standard errors can also fall slightly. The control mean's part of ATT(d) and, with discrete doses, of
  the lowest dose's ACRT(d) and the overall ACRT changes in the same way. Point estimates, degrees of freedom, and
  fits without a survey design or with weights only do not change. (#1015, part of #980)
  - Inference is now NaN, with a warning, for the overall ATT and the event-study bins that use a cohort with a
    single treated unit (before: an understated standard error under PSUs and replicate weights, a model-based one
    under strata or `fpc` alone), and when one PSU holds all but a billionth of the weight of a side.
  - Inference is also NaN when some replicate leaves the treated or the control units of a cell without weight, for
    example BRR with a cohort's treated units in two PSUs; the warning names the cells and the number of replicates.
  - With one dose level, ATT(d) now has exactly the overall ATT's standard error, except where only a single treated
    unit withholds the latter: ATT(d) then keeps its model-based one.
  - With `n_bootstrap > 0` the standard errors agree with the analytical ones, but the percentile intervals are still
    too narrow with few PSUs (coverage 71% with two sites, 90% with ten); prefer the analytical intervals there.
  - Replicate weights with `combined_weights=False`: a replicate that is positive only on units of zero full weight no
    longer counts in the standard errors of the dose curve.
  - Replicate weights on another scale than the full weights (for example when only the full weights were normalised to
    the sample size) no longer distort any standard error of the fit: they are divided by their average total relative
    to the full weights. Before, doubling all replicate weights doubled the overall ATT's standard error, without a
    warning. If you set `replicate_scale` to correct for such a factor, remove that correction; the fit warns when
    `replicate_scale` is set and the scales differ by more than 10%.
  - Event-study standard errors differ from `CallawaySantAnna`'s default ones under these designs. For PSUs without
    strata and with equal weights they equal its `vcov_type="jackknife", cluster=` ones when both fits estimate the
    same cells without anticipation and leaving out a PSU removes none of them.
  - Seeded bootstrap standard errors under strata or `fpc` move within simulation noise when the dose curve fits a
    unit exactly.

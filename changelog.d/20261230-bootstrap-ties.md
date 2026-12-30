### Fixed
- **Bootstrap p-values with a discrete outcome and few units**: draws that are zero in exact
  arithmetic come out slightly above or below zero, and those on the wrong side were not counted,
  so the p-value was too small, without a warning (0.032 instead of 0.156 for `ImputationDiD` and
  `TwoStageDiD` on six units with a yes/no outcome). Draws at rounding level now count as zero in
  every estimator with percentile bootstrap p-values. P-values of outcomes without such ties do
  not change (#1411).
- **`LWDiD` randomization inference with `controls`**: replications equal to the observed estimate
  up to rounding were counted or not at random, so with a discrete outcome the p-value was too
  small and changed when the outcome was rescaled. They now count as ties.

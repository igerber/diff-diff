### Fixed
- **Placebo tests: the confidence interval follows `alpha`**: `placebo_timing_test` and
  `placebo_group_test`, also through `run_placebo_test` and `run_all_placebo_tests`, always
  returned the 95% interval and printed it under the requested level (with `alpha=0.10`, a 95%
  interval as "90% CI"). `PlaceboTestResults.summary()` now names the `alpha` used instead of
  always printing "p < 0.05" or "p >= 0.05", and reports undefined inference (a NaN p-value, for
  example on a constant outcome) instead of evidence consistent with parallel trends. Estimates,
  standard errors and analytical p-values are unchanged; a wild-bootstrap p-value of zero is
  floored by a rule that depends on `alpha`. Fixes #1112.
- **Placebo summaries say what each test shows**: `PlaceboTestResults.summary()` read every
  significant p-value as a "significant placebo effect" and a possible violation of parallel trends,
  so a real effect on a panel with parallel trends got that warning from the permutation and
  leave-one-out tests. The permutation test now says whether the observed effect is unusually large
  compared with reassigned treatment, and leave-one-out gives the range of the estimates with one
  treated unit dropped. Only the fake timing and fake group tests speak about parallel trends. The
  permutation interval is labelled as a range of effects under reassignment, not as a CI, the leave-one-out
  interval as a heuristic range, and the spread of the permutation and leave-one-out estimates as a standard deviation.
- **`permutation_test` on a noiseless panel**: with no effect and no noise all estimates are equal up
  to rounding, and the p-value was arbitrary (0.01 on one backend, 0.91 on the other). Effects
  within rounding of the observed one now count as ties, so the p-value there is 1.
  Without an observed effect (no treated rows after treatment) the p-value is NaN, not the minimum.
- **Intervals at a very small `alpha`**: from about `alpha=1e-16` the critical value shared by the
  estimators was infinite, and so was the interval. Below `alpha=1e-8` it is now computed from the
  upper tail; results at larger levels are unchanged.
- **`HonestDiD` breakdown values: one search from `M = 0`, and what `None` means**:
  `breakdown_value` stopped at `M = 10` and returned `None`, documented as "always significant",
  for any larger value. `sensitivity_analysis` reported 0.0 for a grid that started above the
  breakdown value (also in `DiagnosticReport` and `BusinessReport`, whose default grid starts at
  0.5) and for some grids not in ascending order. Both now step up from `M = 0` and bisect the
  first step that loses the significance or sign the interval has at `M = 0` (a combined interval
  can jump across zero without including it). If the `M = 0` interval includes zero or is undefined
  the value is 0.0, whatever the grid. Under smoothness, where significance can be lost, regained
  and lost again as `M` grows, this finds the first loss; one regained within a single step can
  still be missed (see the docstring). `None` always means "not reached": `breakdown_value` warns
  with the largest `M` searched, `summary()` says "not reached by M = ..." instead of "always
  significant", and the two reports no longer call the result robust to plausible violations. A
  `tol` below floating-point resolution no longer loops forever, an `M_grid` that is empty
  or has a NaN or infinite entry raises `ValueError`, and `sensitivity_analysis` issues the small-sample warning of the smoothness
  interval at `M = 0` also when the grid omits 0. A combined analysis issues its coverage warning
  once per call instead of once per internal fit. `breakdown_value` can differ from earlier
  releases within its `tol`. Fixes #1113.
- **`HonestDiD.breakdown_value` precision under smoothness**: the search stopped within 0.01 in the
  outcome's units, which is coarse for an outcome between 0 and 1 (0.0146 instead of 0.0113 in one
  example with a rate). Without `tol` it now stops within 1% of the standard error of the original
  estimate, so the value scales with the outcome. An explicit `tol` and the other methods are
  unchanged.
- **Reports no longer grade a smoothness or combined breakdown value**: `DiagnosticReport` and
  `BusinessReport` compared it with 0.5 and 1 and called it a multiple of the pre-period variation,
  which holds for relative magnitudes only, so the verdict changed with the outcome's units. They
  now state the value, and `conclusion` is "fragile" only when it is 0. The texts also name
  `HonestDiD.sensitivity_analysis()`, which exists, instead of `sensitivity()`. Fixes #1119.
- **`HonestDiD` smoothness intervals for outcomes in large units**: with several pre-treatment
  periods and standard errors from the tens upward (an outcome in dollars), the interval at
  `M > 0` could be NaN or slightly off, because the solver's tolerances are absolute. The problem
  is now solved in smaller units, so scaling the outcome and `M` up scales the interval with them.
  Results with standard errors well below 1 are unchanged. The relative-magnitudes bounds now use a
  closed form instead of a solver that read limits of 1e20 as infinite; other results agree to
  rounding. The smoothness bounds are solved in units that fit the solver, so for an outcome in very
  small units (standard errors around 1e-6 and below) an empty set is no longer taken for a feasible
  one, which made a combined breakdown value "not reached" instead of 0.0.
- **Reports on a single `HonestDiD` point with an undefined interval**: `DiagnosticReport` and
  `BusinessReport` said that the robust interval includes zero. They now say that it is undefined.

### Behavioral Changes
- **No standard error when one side of the comparison is a single cluster or unit** (#1133):
  `DifferenceInDifferences`, `TwoWayFixedEffects` (static and event study), `StackedDiD`,
  `LPDiD` and `SunAbraham` keep the estimate and return NaN standard errors, t-statistics,
  p-values and confidence intervals, with one warning per fit that names the estimates and
  the side. The data do not show how such a side varies, and the reported standard errors
  were several times too small: with one treated and 20 comparison units and no effect,
  `TwoWayFixedEffects` gave p < 0.05 in 71% of simulated panels.
  - Applies to every variance option (`cluster=False`, `"classical"`, `"hc2"`, Conley, the
    wild cluster bootstrap) except replicate weights, and to `cluster=` columns finer than
    the unit. A survey PSU that the design fixes (a fully enumerated stratum) is exempt. `SunAbraham` and survey fits of `StackedDiD` already did this for clusters;
    `SunAbraham` now also withholds the standard errors of such `cohort_effects` cells.
  - `DifferenceInDifferences.fit(unit=...)` now also tells the fit what the units are for this
    check. Without `unit=`, `cluster=` and a survey PSU it cannot see that a side is a single unit.
  - `DifferenceInDifferences` also does this when only the fixed effects (`absorb=`,
    `fixed_effects=`) leave a side with one unit, for example because all other treated units
    move to another location as treatment starts.
  - The placebo tests that know the units (`run_placebo_test()`, `run_all_placebo_tests()`,
    `placebo_group_test()`, `permutation_test()`, `leave_one_out_test()`) follow the rule for
    their fits. `placebo_timing_test()` has a new optional `unit=` for it.
  - For one treated unit use `SyntheticControl` with placebo tests, `SyntheticDiD` with the
    placebo variance, or `LWDiD(vcov_type="classical")`. Two or three clusters on a side
    still give standard errors that are too small, and the other estimators are still open.
  - `simulate_power()` counts such a replicate as failed instead of as a non-rejection, and
    `diagnose_design()` gives the reason. `simulate_sample_size()` counts a sample size at
    which no replicate has a p-value for this reason as power 0 and goes on to larger ones, and raises
    `RuntimeError` when the largest one it tries is such a size. A search that ends below the
    target power returns the largest size it evaluated, no longer twice that size.

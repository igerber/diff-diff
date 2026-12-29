### Behavioral Changes
- **`check_parallel_trends`, `check_parallel_trends_robust` and `equivalence_test_trends` give other
  standard errors, p-values and verdicts** (#1206, #1323). Shocks that hit both groups and level
  differences between units no longer count as noise, so real trend differences are found more
  often and equal trends can be confirmed.
  - `check_parallel_trends` has a new parameter `unit` (panel data only). With it, the trend
    difference comes from a regression with unit and period effects, clustered by unit (CR2).
    Without it, the gap between the group means is regressed on time, and a warning names the
    assumption this needs. The result has a new key `degrees_of_freedom`. A second new
    parameter, `cluster`, clusters by a coarser level than the unit, such as the state of a county.
  - `equivalence_test_trends`: `mean_difference` is now the difference between the linear trends per
    period step. Without `unit=` there is no default margin, and `equivalent` is None until you
    pass `equivalence_margin`. The default margin with `unit=` is taken within group and pair of
    periods, so it is smaller than before when the groups share shocks.
  - `check_parallel_trends_robust` shuffles the group labels over whole units observed in the same
    periods. The two groups get the same weight among such units, so an uneven exit of units does
    not count as a difference. Without `unit=` it reports the distances but no p-values.
  - The p-values are NaN, with a warning that gives the reason, when a group has fewer than two
    units, when there are too few shuffles or too few ways to assign the labels for a test at the
    5% level, and when the outcome does not vary around the trends. `se_difference` is then NaN, no
    longer 0.0.
  - `ValueError` for a group column with values other than 0/1 or booleans (such rows were ignored),
    a group that changes within a unit, a margin that is not finite and positive, and an
    `n_permutations` that is not an integer of at least 1.
- **`DiagnosticReport` and `BusinessReport`** follow the units in the parallel-trends check of
  two-group designs when `unit` is passed and the data are a panel, and show the warnings of the
  check. If the fit is clustered by another column (`cluster="state"`), the check clusters by it too.
- **`DiagnosticReport` and `BusinessReport` give no parallel-trends verdict for a two-group fit
  until you pass `pre_periods=` or `first_treat=`.** They used the first half of all periods, so a
  treatment that began earlier was reported as a violation of parallel trends. The fit does not
  store when treatment began. Without that information the check is now `inconclusive` and the
  report gives the reason. `BusinessReport` has a new parameter `pre_periods` for this.

### Fixed
- **The trend checks rejected equal trends with `unit=`** when units left the panel unevenly or had
  their own trends (#1323), and rarely confirmed equal trends when both groups shared
  period shocks (#1206).
- **`practitioner_next_steps()`** recommends a placebo refit with the survey design for a survey fit of
  `DifferenceInDifferences`. It recommended `check_parallel_trends` and the placebo
  battery, which cannot use the weights. The refit keeps the sampling units without rows before
  treatment, and the text says to add the covariates and fixed effects of the fit.

### Performance
- **`check_parallel_trends_robust`** computes its shuffles together: 0.25 s instead of 7 s for 5,000
  units, 10 periods and 1,000 shuffles.

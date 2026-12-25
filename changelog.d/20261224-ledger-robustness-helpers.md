### Added
- **`FitLedger` records robustness helpers**: a call from your code to
  `HonestDiD.sensitivity_analysis`, `breakdown_value` or `power_by_M`,
  `sensitivity_plot`, `PreTrendsPower.power_at` or `sensitivity_to_honest_did`,
  `EfficientDiD.hausman_pretest`, `TwoWayFixedEffects.decompose`, or a placebo
  helper (`run_placebo_test`, `run_all_placebo_tests`, `placebo_timing_test`,
  `placebo_group_test`, `permutation_test`, `leave_one_out_test`) is now one
  entry with the helper's name (`source`), its arguments and what it returned.
  The fits it makes inside are still not recorded. The result holds the scalar
  `fields` (a single number as `value`) and, for a sensitivity grid, a
  `power_by_M` table, the horizons of a Hausman pretest or a placebo battery, a
  `grid` with its first 200 rows.
  `to_dataframe()` has a new `grid` column. The record format is now schema 1.2;
  diff-diff 4.2.x reads it.
- **`HausmanPretestResult.cohorts_compared`**: the cohorts that the statistic of
  `EfficientDiD.hausman_pretest` covers. On a panel with missing periods it can
  be fewer than the two ATTs beside it cover. The pretest already warned about
  that; the result and its ledger entry now show it too.

### Changed
- **`FitLedger` read-outs name entries**: `summary()` says "entries recorded"
  instead of "fits recorded", and `python -m diff_diff ledger show` prints the
  function after the class for an entry not made by `fit`, as in
  `HonestDiD (compute_honest_did)`.

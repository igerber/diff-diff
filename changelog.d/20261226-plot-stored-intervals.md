### Behavioral Changes
- **`plot_event_study` draws the intervals that the fit stored**: a results object
  passed directly (`SunAbraham`, `StackedDiD`, `SpilloverDiD`, `LWDiD`,
  `ChaisemartinDHaultfoeuille`, and bootstrap fits of `ImputationDiD`, `TwoStageDiD`
  and `ContinuousDiD`) was drawn with `effect +/- z * se` at the `alpha` of the plot.
  The figure disagreed with `summary()` for bootstrap percentile intervals,
  t intervals and fits with another `alpha`. It now shows the stored intervals, as
  it does for `aggregate("event_study")` tables, and an `alpha` other than the
  level of the fit gives a `UserWarning` and has no effect. To change the level, fit
  the estimator with that `alpha`. `WooldridgeDiDResults.plot_event_study()`
  draws the stored t intervals too. Plots from `effects=`/`se=` and DataFrame rows
  whose band is missing or switched off (`use_cband=False`) still compute intervals
  from the standard errors at `alpha`. Estimates and stored inference are unchanged;
  replace figures made with an earlier release. Fixes #1169.
- **`plot_event_study(reference_period=...)` draws no intervals when the effect of that
  period is itself an estimate**, and gives a `UserWarning`. The effects were shifted but
  the intervals ignored the sampling error of the subtracted estimate and could be far
  too narrow (a 95% interval that covered the true difference in 18% of 200 simulated
  fits). This applies to results objects, tables, DataFrames and `effects=`/`se=`; for the
  last two, a period with a positive standard error counts as an estimate. For intervals,
  refit with that period as the reference, or omit `reference_period`. Naming the
  reference that the fit used shifts nothing and now keeps the stored intervals.

### Fixed
- **`plot_event_study` ignored `reference_period=` for a
  `ChaisemartinDHaultfoeuille` results object**: the effects are now normalized to that
  horizon, as for its `aggregate("event_study")` table.
- **`WooldridgeDiDResults.plot_event_study(alpha=...)`** raised `TypeError`.

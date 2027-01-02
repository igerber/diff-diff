### Behavioral Changes
- **Frequency weights under a `survey_design` count every copy**: with `weight_type="fweight"` and
  no named `psu` or `cluster`, each copy of a row is now a sampling unit, as in the same data
  written out (the `SunAbraham` bootstrap with weights only differs slightly from that of the
  written-out data). Until now each stored row counted once, so standard errors were too large, by
  about `sqrt(w)` when all frequencies equal `w`. Degrees of freedom and `n_psu` count copies too.
  Rows of frequency 0 no longer count; where there are many, standard errors can rise slightly. This
  changes `DifferenceInDifferences`, `TwoWayFixedEffects`, `SunAbraham`, `EfficientDiD`,
  `LinearRegression`, `aggregate_survey`, and `ContinuousDiD` with weights only. Estimates do not
  change, and neither do fits whose frequencies are all 1, except for the `SunAbraham` bootstrap
  with an `fpc`. Part of #1479.
  - A named `psu=` or `cluster=` still holds all copies of its rows. The clustering by unit that
    `SunAbraham` does on its own counts the copies.
  - An `fpc` is compared with the number of copies, so one below the sum of the frequencies raises.
  - The `SunAbraham` bootstrap now runs with frequency weights and an `fpc`; it returned NaN.
  - `aggregate_survey`: `min_n` and the variance of cells below it count observations instead of
    stored rows, in every `fweight` design. `cell_n` still reports stored rows.
  - `ContinuousDiD` still counts stored units with `strata` or `fpc` (#1479).
  - Fits saved by an earlier version keep their old standard errors. Fit again to update them.

### Fixed
- **`SunAbraham(cluster=False)` bootstrap with an `fpc`**: the `fpc` counts rows there, but the
  bootstrap compared it with the number of units, so its standard errors were too large, also for
  sampling weights. It now uses the sampling fraction of the rows, as the analytical standard error does.
- **`SunAbraham` bootstrap on an outcome without noise**: a standard error that is only rounding residue
  (at most `1e-12` of the largest outcome) is now NaN with a warning, like the p-value and interval.
  The fit could report a small p-value for an effect of 0. Analytical standard errors are still open
  (#1079).

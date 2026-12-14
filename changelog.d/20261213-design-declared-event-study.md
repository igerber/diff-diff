### Added
- **Placebo event study and planning for declared treated units
  (experimental)**: `diagnose_design(treated_units=..., n_pre=...,
  event_study=True)` now records the placebo event study from the no-effect
  fit of the declared units at every placebo date, and `PreTrendsPower` and
  `HonestDiD.power_by_M` accept the result.
  - Planned pre-trend power for declared units is counted over the placebo
    dates, not taken from Roth's (2022) formula: each date's pre-trend test,
    as its fit reports it, accepts a violation on an interval of its size;
    power is the share of dates that reject, in the weaker direction, and the
    minimum detectable violation is exact. `PreTrendsPowerResults.critical_value`
    is NaN for these results, and `PreTrendsPower.alpha` must equal the
    diagnosis `alpha`.
  - `HonestDiD.power_by_M` scores each date's robust interval, with the
    effective number of dates (dates / window length) in its size rule.
  - Both raise `ValueError`, naming the failed check and its cause, when the
    estimator failed a size check of the diagnosis.

### Fixed
- `plot_pretrends_power` draws the target-power line at the target of the
  curve or result it is given (it drew 80% for a curve planned at another
  target unless `target_power` was passed again); 0.80 remains the default
  for raw values and DataFrames. Given a single `PreTrendsPowerResults`, it
  now also draws that result's evaluated power at its violation magnitude.

### Internal
- **Design-stage benchmarks name their checks**: the pass/fail conditions of
  `benchmarks/python/placebo_dates_size_check.py` (and its committed JSON) are
  named by what they test (effective-count, MDE, over-rejection and
  sound-design checks) instead of lettered gates; the new
  `benchmarks/python/placebo_dates_event_study.py` follows the same naming.

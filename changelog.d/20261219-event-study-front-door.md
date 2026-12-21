### Added
- **`event_study()`: one call signature for the staggered event-study estimators.**
  `event_study(data, outcome, unit, time, first_treat, estimator)` fits one of
  `CallawaySantAnna`, `SunAbraham`, `ImputationDiD`, `TwoStageDiD`, `EfficientDiD`,
  `WooldridgeDiD`, `StackedDiD` or `LPDiD` and returns its event study as
  `EventStudyResults`, with the estimates and standard errors of the class itself.
  `estimator` is a name or a configured instance; `covariates=` and `survey_design=` are
  optional.
  - A name uses the class defaults, except that pre-period rows are reported:
    `base_period="universal"` for `CallawaySantAnna`, `pretrends=True` for `ImputationDiD`
    and `TwoStageDiD`. With a replicate-weight survey design `ImputationDiD` is fitted
    without pre-period rows, with a warning. An instance is fitted as configured.
  - Never-treated units may be coded `0` or `inf` for every estimator. Missing, fractional
    or non-numeric labels, negative cohorts, a `0` code when some periods are below 0, and
    cohorts that vary within a unit are refused before any fit, as is
    `LPDiD(non_absorbing=...)`, which needs an observed treatment column.
  - `FitLedger` records one entry per call, with the arguments passed to `event_study()`.

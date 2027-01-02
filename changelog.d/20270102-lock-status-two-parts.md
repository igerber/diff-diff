### Added
- **A design lock now says separately whether the locked analysis was run and whether the
  study has the diagnosed design.** `DesignReconciliationResults` has `choices_status`
  (estimator, settings, columns, alpha) and `design_status` (data and realized design). A
  diagnosis uses untreated periods only, so a study with more adoption periods or a longer
  follow-up than the placebo design was reported only as `deviates`, like a changed
  analysis. `status` keeps its meaning.

### Changed
- `FitLedger.report(lock=)`, `BusinessReport` and `DiagnosticReport` name the differences
  between the study and the diagnosed panel with their numbers, for example "adoption
  cohorts (3, diagnosed 2)". The ledger entry of `DesignLock.fit` records them (ledger
  schema 1.4, older ledgers still load); unit names are not recorded there.

### Fixed
- `DesignLock.reconcile` no longer reports a deviation when a `fit()` keyword is passed in
  `estimator_kwargs` at its default, such as `covariates=None`, and the lock leaves it out, or
  the other way round.

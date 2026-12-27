### Fixed
- **`diagnose_design()` with units drawn at random refuses an estimator whose settings leave an
  adoption period out**, with the setting to change: `StackedDiD` when its
  `kappa_pre`/`kappa_post` window does not fit around every one of several `cohort_periods`, and
  `EfficientDiD(control_group="last_cohort")`, which uses the last one as controls. Before, the
  size check, the power and the minimum detectable effect described a smaller design than the
  declared one.

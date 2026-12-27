### Fixed
- **`diagnose_design()` with units drawn at random refuses an estimator whose settings leave one
  of several adoption periods out**, with the setting to change: `StackedDiD` when its
  `kappa_pre`/`kappa_post` window around one of them runs past the panel, and
  `EfficientDiD(control_group="last_cohort")`, which uses the last one as controls. A draw whose
  fit leaves an adoption period out for another reason, such as a period that the calendar skips,
  now counts as lost. Before, the size check, the power and the minimum detectable effect
  described a smaller design than the declared one.

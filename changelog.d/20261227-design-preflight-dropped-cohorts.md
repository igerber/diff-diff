### Fixed
- **`diagnose_design()` pre-flight refuses estimators that drop an adoption period**:
  `StackedDiD` with a `kappa_pre`/`kappa_post` window that trims an adoption event
  and `EfficientDiD(control_group="last_cohort")` (which uses the last adoption
  period as controls) now raise `ValueError` in pre-flight naming the dropped
  adoption period(s) and the setting to change, instead of scoring fits on fewer
  adoption periods than the placebo draw contained.

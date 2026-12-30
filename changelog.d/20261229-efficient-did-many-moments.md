### Fixed
- **EfficientDiD warns when PT-All can understate uncertainty.** Without
  covariates, many pre-treatment periods relative to a group's size can make
  standard errors too small, even with the multiplier bootstrap. The warning
  suggests `pt_assumption="post"`. Estimates and standard errors are unchanged. Fits with
  covariates have the same problem and do not warn yet (#1367).

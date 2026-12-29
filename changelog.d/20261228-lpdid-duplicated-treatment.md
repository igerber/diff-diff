### Fixed
- **`LPDiD` no longer reports a treatment effect that a covariate duplicates**: the direct-inclusion
  regressions returned a finite coefficient and inference when the rank handler kept the treatment
  entry and dropped a covariate containing it. The affected horizons and pooled windows now report
  NaN for the effect and its inference, including under survey weights when the columns are collinear
  only on observations of positive weight. Warn mode explains why the effect is unidentified;
  silent and error modes keep their rank-deficiency behavior. Redundant nuisance columns that do not
  confound the treatment leave the identified effect unchanged. Fixes #1305.

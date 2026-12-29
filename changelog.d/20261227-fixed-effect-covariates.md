### Fixed
- **ImputationDiD and TwoStageDiD** now raise a `ValueError` that names any
  unit or time column listed in `covariates` and explains why to omit it.

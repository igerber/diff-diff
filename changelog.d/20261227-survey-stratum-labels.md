### Fixed
- Survey design warnings and errors name a stratum by its label instead of an internal
  number, also with `cluster=`, in the bootstrap and in `SyntheticDiD`. The warning about
  a single certainty PSU without strata no longer says that it contributes zero variance:
  the design-based standard error is `NaN`. Fixes #1250.

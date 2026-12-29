### Fixed
- **`ImputationDiD` and `TwoStageDiD`: `summary()` labels the clustered variance "CR0"**, not "CR1".
  Neither variance has the small-sample factor `G/(G-1)` that CR1 stands for. Only the label
  changes: standard errors, p-values and `vcov_type="hc1"` stay as they were. Without a survey
  design, the per-lead pre-trend regression of `ImputationDiD(pretrends=True)` does use CR1.

### Documentation
- **Tutorial 11 (`ImputationDiD`)**: under normal, spherical errors the pre-trend test is
  independent of the effect estimate, but not exactly of its standard error, interval or p-value.

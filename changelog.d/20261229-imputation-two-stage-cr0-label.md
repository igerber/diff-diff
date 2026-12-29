### Fixed
- **`ImputationDiD` and `TwoStageDiD`: `summary()` labels the clustered variance "CR0"**, not "CR1".
  Neither variance has the small-sample factor `G/(G-1)` that CR1 stands for. Only the label
  changes: standard errors, p-values and `vcov_type="hc1"` stay as they were. The per-lead
  pre-trend regression of `ImputationDiD(pretrends=True)` does use CR1 and is not affected.

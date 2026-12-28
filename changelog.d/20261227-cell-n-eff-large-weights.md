### Fixed
- **`aggregate_survey` no longer stops with `OverflowError` on very large weights**: `cell_n_eff`
  was formed from `sum(w)**2` on the cell's weights, which frequency and replicate-weight designs
  keep on the raw scale. It is now formed from weights relative to the cell's largest one.

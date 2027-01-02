### Fixed
- **`EfficientDiD(control_group="last_cohort")` with zero-weighted latest cohort**:
  select the pseudo-control cohort and period cutoff from treatment cohorts
  with positive total survey weight, keeping zero-weighted units in the survey
  design for variance estimation (#1511).

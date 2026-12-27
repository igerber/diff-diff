### Fixed
- **`WooldridgeDiD(cohort_trends=True)` with a categorical unit column**: when already-treated units
  were left out of the sample, `cohort_trend_coefs` held wrong or NaN slopes, because the categories
  of those units still got a dummy column each. The slopes now match those of a fit with integer
  unit ids.

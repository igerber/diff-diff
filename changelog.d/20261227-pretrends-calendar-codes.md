### Fixed
- **`PreTrendsPower` warns when period labels are calendar codes whose differences do not count
  periods**, such as `202312, 202401` for months, and the same for weeks, quarters and days written
  as numbers. On a `TwoWayFixedEffects` event study, the linear violation counted these two months
  as 89 periods, so the minimum detectable violation was far too small, without a warning. The
  numbers do not change. Use `pandas.Period` labels or number the periods.

### Fixed
- **`PreTrendsPower` warns when period labels are calendar codes whose differences do not count
  periods**, such as `202312, 202401` for months. The same goes for weeks and quarters written as
  numbers (years 1800 to 2200, like months) and for days. On a `TwoWayFixedEffects` event study, the
  linear violation counted these two months as 89 periods, so the minimum detectable violation was
  far too small, without a warning. The numbers do not change. Use `pandas.Period` labels or number
  the periods.

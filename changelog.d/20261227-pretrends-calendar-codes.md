### Fixed
- **`PreTrendsPower` warns when period labels are calendar codes whose differences do not count
  periods**, such as `202312, 202401` for months. On a `TwoWayFixedEffects` event study, the linear
  violation counted these two months as 89 periods, so the minimum detectable violation was far too
  small, without a warning. The numbers do not change. Recognized are months (`202312`), ISO weeks
  (`202352`) and quarters (`20234`) of the years 1800 to 2200, and days (`20231231`). Other codes are
  still subtracted as numbers without a warning, so use `pandas.Period` labels or number the periods.

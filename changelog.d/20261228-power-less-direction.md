### Fixed
- **`PowerAnalysis(alternative="less")`: effects have the sign of the test**: the default grid of
  `power_curve()` contained only increases, so power for a test of a decrease fell from 5% to 0% as
  the effect grew. The grid now runs from 0 to -2.5 times the MDE. `mde()` reports `effect_size` as
  `-mde`, the value to pass to `power()`; `mde` itself stays a positive size.
  For the marker in `plot_power_curve`, pass `mde=result.effect_size`. The dot on the curve is
  now also right when the effects on the curve are decreasing.
  Effects you pass yourself, `"two-sided"` and `"greater"` are unchanged. Fixes #1319.

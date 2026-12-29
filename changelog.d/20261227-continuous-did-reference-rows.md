### Fixed
- **`ContinuousDiD` marks the universal base period as reference**: with `base_period="universal"`,
  `aggregate("event_study")` now sets `is_reference` on each event time made only of base-period
  cells, so the normalized 0 no longer reads as a placebo estimate of exactly 0. As on other
  reference rows, `se` is now NaN there (it was 0 on analytical fits). Estimates and inference on
  the other rows are unchanged. With `anticipation` above 0 the event study still starts after the
  base period, so it has no reference row (#1326). Results saved by an earlier version keep their rows unmarked until
  re-fit. Fixes #1276.

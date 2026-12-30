### Fixed
- **`plot_event_study(results=...)` no longer invents a reference period at `-1` on raw results**:
  on the raw `event_study_effects` route, results without a `reference_period` attribute or an
  `is_reference` row (such as a bootstrapped `ContinuousDiD(base_period="varying")` fit) no longer
  style event time `-1` as the reference period. A declared `reference_period` is kept without
  `int()` truncation (so `-0.5` is not turned into `0`), and plotting keeps exact period labels
  in an `object` column with row-index positions so mixed integer and float horizons beyond
  `2**53` do not collapse onto one position. Fixes #1139.

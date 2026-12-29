### Fixed
- **`LPDiD(absorb=)` failed on nested effects in a small panel.** Redundant dummy
  columns counted as parameters, so a horizon with few rows raised "Fewer
  observations than parameters" or had no standard error. The fit now drops them,
  with a `UserWarning`, when a horizon has no more rows than design columns.
  `rank_deficient_action="error"` keeps the previous behavior. Fixes #1283.

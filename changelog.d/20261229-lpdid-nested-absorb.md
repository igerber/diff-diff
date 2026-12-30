### Fixed
- **`LPDiD(absorb=)` failed on nested effects in a small panel.** Redundant dummy
  columns counted as parameters, so a horizon with few rows raised "Fewer
  observations than parameters" or had no standard error. The fit now drops them,
  with a `UserWarning`, when a horizon has no more rows than design columns. The
  regression adjustment (`reweight=True`) still raises there. With a survey design,
  a horizon without a residual row now has no standard error instead of one near zero.
  `rank_deficient_action="error"` keeps the previous behavior. Fixes #1283.

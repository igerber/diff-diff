### Fixed
- **Staggered `TripleDifference`: standard errors of single cells no longer shrink when other
  cohorts are in the panel** (#1256): a group-time effect that combines several comparison
  cohorts had an analytical standard error too small by the share of units that take part in
  the cell (25% too small when a quarter of the units do not). Without survey weights,
  estimates, event-study, group and overall standard errors and the bootstrap are unchanged.
  R's `triplediff` made the same correction in 0.3.0.
- **Staggered `TripleDifference` with unequal survey weights: standard errors** (part of #1248):
  influence functions were combined on inconsistent weight scales. Cells, aggregates and the
  bootstrap change. With one cohort weighted 3:1, 95% intervals of single cells covered 80% of
  simulated panels, now 95%. With several comparison cohorts the effects change too, because
  the influence functions weight them.
- **Staggered `TripleDifference`: comparison cohorts that agree exactly** now always take the
  documented fallback with its warning. Rounding error could hide that their covariance is
  singular, and the standard error of the cell was then too small without a warning.

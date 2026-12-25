### Fixed
- **`LWDiD(estimation_method="psm")` no longer depends on row order**
  (#1085): with replacement (the default), each treated unit is now matched to every control
  tied at the last matched distance, and their outcomes are averaged. Previously the positions
  of the tied controls in the data decided which `n_neighbors` of them were used, without a
  warning. The ATT can change when more controls are tied at that distance than were used, which
  is common with binary or categorical covariates, on both the `treatment=` and the
  `first_treat=` path. Distances that differ by at most `1e-8` count as tied, and the caliper
  is applied with the same tolerance, so a control up to `caliper + 1e-8` away can now be
  matched.
  With `with_replacement=False`, treated units are now matched in the order of their unit
  identifiers instead of row order, and of several tied controls the first identifiers are
  taken. That ATT changes if the rows were not sorted by unit, or if controls are tied. It
  still depends on how the units are labelled, which is now documented.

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
- **`LWDiD(estimation_method="psm")` with several adoption dates no longer gives weight to
  treated units without a match** (#1131): when a `caliper`, or matching without replacement,
  left treated units unmatched, the cohort, event-study and overall ATT still weighted cells
  and cohorts by all treated units. The weights are now the matched treated units, as
  documented. This changes no cohort-time ATT, and nothing when every treated unit is matched.
  `n_treated` and `n_obs` now count matched treated units only, with one adoption date
  (`treatment=`) as well as with several. With several, `n_obs` still includes an unmatched
  treated unit that another cell uses, for example as a control of an earlier cohort.
- **`LWDiD` with several adoption dates:** the overall `n_treated` no longer counts treated units
  that were in the sample only as controls of an earlier cohort or only in pre-treatment cells,
  for every estimation method. It is the number of treated units behind the overall ATT.
  When the overall ATT comes from the composite regression, `n_obs` and `n_control` now describe
  that regression's sample too; on unbalanced panels they could leave out units it used.

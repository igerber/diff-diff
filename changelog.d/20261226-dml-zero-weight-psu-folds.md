### Fixed
- **`DMLDiD` with a survey design: PSUs without a positive-weight unit no longer count for the
  cross-fitting folds** (#1022). This applies when the PSU is coarser than the unit and some PSU
  holds only zero-weight units, for example units with no observed outcome or outside a
  `SurveyDesign.subpopulation()`. Before, with missing outcomes and `n_folds` above the number of
  PSUs with an observed unit, the fit raised "Could not estimate any group-time effects". The
  folds are now capped by the PSUs with a positive-weight unit and assigned among those only, so
  with the default learners the ATTs match those of the fit without the zero-weight PSUs, as long
  as leaving them out changes neither the comparison cells nor the kind of folds.
  With `subpopulation()` or zeros in the weight column, the ATT for a given `seed` and the
  skipped cells can change.
  A design with a single positive-weight PSU, which could not be fitted before either, is now
  refused with an error that names the cause.

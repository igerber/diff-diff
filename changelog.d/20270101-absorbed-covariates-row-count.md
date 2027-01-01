### Fixed
- **`ImputationDiD` and `TwoStageDiD` no longer fail on a long list of covariates that the unit effects
  absorb**: with more covariates than untreated rows the fit stopped with "Fewer observations than
  parameters", although baseline characteristics copied to every wave drop out of the model. They are now
  dropped with a warning, as in a shorter list. Too many other covariates are still refused. Other fits
  do not change. Fixes #1474.

### Fixed
- **Survey fits with `cluster=`: a stratum with a single cluster is now reported** (#1148). When
  the `SurveyDesign` has `strata` but no `psu`, the clusters become the PSUs, and with the default
  `lonely_psu="remove"` a stratum with one cluster is left out of the standard error. The fit now
  warns about it, as it already did for the same column passed as `SurveyDesign(psu=...)`.
  `SunAbraham`, `ImputationDiD`, `TwoStageDiD` and `LPDiD`, which cluster by unit by default, also
  warn without `cluster=` about a stratum with a single unit. A design without strata whose rows
  are all in one cluster now warns too, as with `psu=`. Estimates and standard errors do not
  change. A population size (`fpc=`) below 1 for a stratum with a single cluster now raises a
  `ValueError`, also as with `psu=`; before, the fit reported a standard error.

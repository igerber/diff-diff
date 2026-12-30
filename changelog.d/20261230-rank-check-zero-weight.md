### Fixed
- `ImputationDiD` and `TwoStageDiD` with a survey design: the rank condition check
  no longer names a unit or period whose treated rows all have weight zero, so
  `rank_deficient_action="error"` no longer refuses a subpopulation because of
  units outside it.

### Fixed
- **`WooldridgeDiD` logit and Poisson fits accept more survey subpopulations**: rows outside a
  `SurveyDesign.subpopulation()` domain could stop the fit although they have weight zero. An outcome
  code such as -999 in those rows no longer counts as out of range, and leaving out the never-treated
  units no longer makes the design rank-deficient, which `rank_deficient_action="error"` refused.
  Estimates do not change. Fixes #1439.

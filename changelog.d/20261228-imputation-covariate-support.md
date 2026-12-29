### Fixed
- **`ImputationDiD` and `TwoStageDiD` leave out treated observations whose covariates the
  untreated observations do not cover** (#1313). Both estimate covariate effects on
  untreated observations. If a covariate, or a combination of covariates, moves only after
  treatment (for example a count that is zero until treatment), these say nothing about its
  effect. It was counted as zero, and the ATT depended on how the covariates were written.
  Such observations now have a `NaN` effect, all averages use the remaining ones, and a
  warning gives their number and the covariates.
  - Some fits lose their number: if the covariate moves for every treated observation, the
    ATT is now `NaN`. Leaving out that covariate gives the earlier number, which is not
    adjusted for it.
  - The warning is also given under `rank_deficient_action="silent"`, and so is the one for
    replicates that lose observations because of covariates; `"error"` raises.
  - Replicate weights: each replicate follows the same rule, so an estimate that some
    replicate cannot support has a `NaN` standard error, also under
    `rank_deficient_action="error"`.
  - Fits whose covariates are covered do not change. The limits (relative tolerances of
    `1e-7`) are in `docs/methodology/REGISTRY.md`.

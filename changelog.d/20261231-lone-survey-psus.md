### Fixed
- **Survey fits: PSUs that show no sampling variance no longer count as clusters** (#1133).
  `DifferenceInDifferences`, `TwoWayFixedEffects`, `StackedDiD`, `LPDiD`, `SunAbraham`,
  `WooldridgeDiD`, `ImputationDiD`, `TwoStageDiD`, `EfficientDiD` and
  `HeterogeneousAdoptionDiD(design="mass_point")` now follow the rule of `CallawaySantAnna`. A side of
  an estimate needs two PSUs that the variance uses, and the estimate otherwise keeps its value and
  has no standard error, t-statistic, p-value or interval, with one warning.
  - Census and certainty PSUs do not count next to sampled ones. One sampled and one census PSU on
    the treated side gave a standard error of 0.33 against a true spread of 0.74, and p < 0.05 in 32%
    of panels without an effect. A side in census or certainty PSUs only keeps its standard error.
  - PSUs that `lonely_psu="remove"` (the default) leaves out of the variance, because they are alone
    in their stratum, do not count either. Two of them gave 0.29 against 0.73, and p < 0.05 in 45%
    of panels. A side in one such PSU used to be exempt and is withheld now.
    `lonely_psu="adjust"` keeps them.
  - Next to such PSUs, a sampled PSU counts only if its outcomes have a weight in the fitted
    regression, covariates included. With the policy of one region as a covariate, a side of two
    sampled PSUs and a census one gave 0.65 against 0.92.
  - In a `SunAbraham` bootstrap under `lonely_psu="adjust"`, a PSU does not count if it is the only
    one that is alone in its stratum: no draw varies it.

  No estimate changes, and neither do fits with replicate weights.

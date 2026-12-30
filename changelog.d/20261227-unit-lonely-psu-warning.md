### Fixed
- **Survey fits without `psu=`: a stratum with a single unit or row is now reported** (#1243). When
  the `SurveyDesign` has `strata` but no `psu`, each unit or each row is its own PSU, and with the
  default `lonely_psu="remove"` a stratum with one of them is left out of the standard error. The
  fit now warns about it, as it already did when the design named that column as `psu`. Estimates
  and standard errors do not change.
  - One unit in the stratum: `CallawaySantAnna`, `EfficientDiD`, `ContinuousDiD`, `DMLDiD`,
    `HeterogeneousAdoptionDiD`, the staggered mode of `TripleDifference`, `SpilloverDiD` with
    `vcov_type="conley"`, and the bootstrap of `SunAbraham(cluster=False)`.
  - One row in the stratum: `DifferenceInDifferences`, `TwoWayFixedEffects`, `WooldridgeDiD`, the
    2x2x2 mode of `TripleDifference`, `aggregate_survey`, `LPDiD` and `SunAbraham` with
    `cluster=False`, and `CallawaySantAnna` and `DMLDiD` with `panel=False`.

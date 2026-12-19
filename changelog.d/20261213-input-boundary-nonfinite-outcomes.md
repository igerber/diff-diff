### Fixed
- **A missing or infinite outcome no longer gives a silent or wrong result.**
  Before, `ImputationDiD` returned a finite ATT for an outcome holding `NaN` or
  `inf`, with no warning; `ChaisemartinDHaultfoeuille` returned an ATT of
  `-inf` for an `inf` outcome; `TwoStageDiD` returned `NaN` with a warning
  that blamed unidentified fixed effects; `SyntheticDiD` and
  `BaconDecomposition` returned `NaN` with only solver warnings; and
  `TripleDifference` returned `NaN` for an `inf` outcome. These now raise
  `ValueError` at entry, naming the estimator, the column and the count.
- **`LPDiD` and `TROP` no longer handle missing outcomes silently.** `LPDiD`
  skipped the affected differences and `TROP` masked missing control cells
  without a warning; both now warn, naming the column and the count.
- **`TROP(method="global")` no longer reports an effect it cannot identify.**
  When missing outcomes left a treated cell with no identified control support
  (for example, a period with no observed control outcome), the global method
  reported an effect for it anyway (7.28 for one unit where the complete panel gave
  2.19, on an 8-unit example). It now gives that cell no effect and warns,
  as the local method already did. If the estimable cells carry zero survey
  weight, the ATT and all its inference are NaN, with a warning, instead of an
  error.
- **`TROP` bootstrap standard errors no longer include unidentified effects
  when the full sample shows the risk.** The Rust bootstrap (both methods)
  could fit a resample that had lost a treated cell's only positively-weighted
  control, giving a wrong standard error with no warning: 2.24 (local) and 2.68
  (global) where the guarded refits give 0.545, on an 8-unit panel whose
  distant controls get zero kernel weight. A bootstrap with a missing control
  outcome (including a treated unit's pre-period), or with a zero kernel weight
  on an observed control, now runs the guarded Python refits, as does a missing
  treated outcome under survey weights (a draw whose observed treated cells all
  have zero weight fails there instead of making the SE NaN). In an unweighted
  fit a missing treated outcome alone keeps the Rust bootstrap, which skips it
  as the refits do. These leave out the treated cells a resample cannot
  support, and count the draw as failed when its ATT is undefined: no
  estimable treated cell remains, or the estimable cells have zero survey
  weight. Support lost only through a draw's recomputed weights is not yet
  caught on the Rust path.
- **`TROP` Python bootstrap refits keep the full calendar.** A resample with
  no row for some period (possible on an unbalanced panel) was refit on a
  shortened calendar; for `method="global"` that moved the pre/post split and
  dropped a pre-treatment period from the unit distances (draws 18.9994 and 19,
  SE 0.0004, where the full calendar gives 11 and 19, SE 5.66). Each refit now
  uses the full sample's period index.
- **`TROP(method="global")` Python bootstrap keeps large unit IDs distinct.**
  With a `uint64` unit column whose treated IDs fit in `int64` and whose
  control IDs do not (such as `2**63` and `2**63 + 1`), the resampling pools
  were combined through `float64`, which merged the two controls and left the
  standard error NaN. The pools now keep the unit column's dtype.
- **`TROP(method="global")` with every treated pre-period outcome missing**
  returns NaN effects and inference with a warning instead of raising
  "All weights are zero".
- **`CallawaySantAnna(panel=False, estimation_method="dr")` with covariates no
  longer fails on one missing outcome.** It raised an error from the nuisance
  regression. Without a survey design the row with the missing outcome now
  leaves the sample; with a survey design, as with the other estimation
  methods, each (group, time) cell that uses the missing outcome is left
  unestimated (a missing outcome in a shared base period affects every cell
  of that cohort that uses it).

### Behavioral Changes
- **Non-finite outcomes are refused at entry** (input contract IC-03,
  `docs/input-contract.md`), in a native `float64` column as in any other
  dtype. `ChainedDiD` accepts missing outcomes, which its method reads as
  unobserved unit-dates. Seven other estimators document how they handle
  missing outcomes and keep accepting them, now always with a warning that
  names the column:
  `CallawaySantAnna`, `ChangesInChanges`, `DMLDiD`, `LPDiD`, `RDPlot`,
  `RegressionDiscontinuity` and `TROP`. They also accept a missing value in a
  nullable, Arrow, Sparse or `object` column, which fits like `NaN` in a
  `float64` column. `ChaisemartinDHaultfoeuille` accepts a missing outcome on
  a zero-weight row of a survey design, which it treats as out of sample, and
  `SyntheticControl` accepts one on a unit it leaves out (neither the treated
  unit nor a donor).
- **An infinite outcome is refused everywhere.** `DMLDiD`,
  `RegressionDiscontinuity` and `RDPlot` used to drop rows with an infinite
  outcome with a warning; they now raise `ValueError`.

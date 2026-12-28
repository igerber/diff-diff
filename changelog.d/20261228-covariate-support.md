### Fixed
- **No estimate when comparison units do not cover the covariates of treated units**
  (#1269). With covariates, `CallawaySantAnna`, `TripleDifference`, `LWDiD`,
  `LPDiD(reweight=True)` and `ChangesInChanges` predict the outcome of treated units
  from comparison units. If some treated unit has values that no comparison unit helps
  to predict, for example a region without never-treated units, the effect depended on
  which region was the omitted one. The estimate is now `NaN` with a warning that names
  the cells and covariates.
  - The overall ATT and other averages over cells use the remaining cells, so they can
    change. The overall ATT of common-timing `LWDiD` and of `LPDiD` is a fit of its own
    and is checked separately.
  - `CallawaySantAnna` and staggered `LWDiD` cells carry
    `skip_reason="uncovered_covariates"`. Staggered `TripleDifference` leaves out the
    comparison cohort concerned, and the cell if it has no other. Common-timing `LWDiD`
    leaves such periods out of the event study.
  - `ipw` follows the same rule: its number did not depend on the coding but was biased.
    `LWDiD` matching (`psm`) is unchanged.
  - `CallawaySantAnna`, `TripleDifference` and `LPDiD` raise an error instead under
    `rank_deficient_action="error"`. Jackknife refits of `CallawaySantAnna` leave out the
    cell instead.
  - `LWDiD` fits with one common slope (small samples) are withheld only if treatment is
    itself a combination of the covariates, for example when all treated units are in a
    region without control units. The standalone `randomization_inference()` and
    `wild_cluster_bootstrap()` functions refuse data without an identified effect.
  - `LWDiD` and `ChangesInChanges` bootstrap draws, and permutations of
    `LWDiDResults.randomization_test()`, that lose coverage count as failed, so these
    standard errors and p-values can change for fits with a rare category.
  - Limits (a tolerance of `1e-7`, cells with fewer rows than parameters in repeated
    cross-sections) are in `docs/methodology/REGISTRY.md`.
- **`LWDiD` bootstrap draws estimate the model of the fit.** With covariates,
  `estimation_method="reg"` fits one slope for both groups in small samples and separate
  slopes otherwise. Each bootstrap draw made that choice again from its own size, so draws
  of few or uneven clusters could mix the two models in one standard error. Draws with
  fewer units than regression columns are no longer discarded when the columns are
  redundant (dummies of regions that were not drawn).

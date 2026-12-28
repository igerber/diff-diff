### Fixed
- **Absorbed fixed effects on panels where units overlap in a long chain** (for example customers
  joining daily, each seen for a few days): the iteration that removes the effects gave up after
  10,000 rounds, and the fit warned but still reported an estimate, standard error and p-value that
  could be far off (ATT -0.354 instead of -0.096 in one panel of 2,020 units). Another solver now
  finishes such fits. The warning stays where that one is not used or gives up as well: with
  extremely uneven weights, with values of one column more than a factor of 1e9 apart, or in some
  designs with three or more partly redundant effects. REGISTRY.md ("Absorbed Fixed Effects with
  Survey Weights") lists its limits. This changes `DifferenceInDifferences(absorb=)`, static `TwoWayFixedEffects`, `SunAbraham`,
  `WooldridgeDiD` (OLS), `BaconDecomposition`, `ImputationDiD`, `TwoStageDiD`, `SpilloverDiD` and
  their replicate-weight and bootstrap refits, only where they warned that the fixed effects did
  not converge. All other results stay the same (#1185).

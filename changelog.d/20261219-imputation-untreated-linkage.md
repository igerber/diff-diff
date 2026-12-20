### Fixed
- **`ImputationDiD` and `TwoStageDiD` no longer impute treated observations that the
  untreated observations cannot identify**. The unit and period effects behind an
  imputation are only identified together when untreated observations link the unit to
  the period. Where they did not, for example when a cohort's only untreated period is one
  in which no other unit is observed, the ATT moved with the level of that cohort, with no
  warning, and `rank_deficient_action="error"` did not raise. On a 90-unit panel with a
  true effect of 2, the ATT was 4.96 (p = 0.011 for `ImputationDiD`, 3e-25 for
  `TwoStageDiD`) when the cohort's level was 5 higher; it is now 2.03 (SE 0.25). Such
  effects are NaN, all estimates average the remaining treated observations, and a warning
  gives the count and the units; `"error"` raises. Linked panels are unchanged.
  - Replicate-weight SEs had the same problem when a replicate removes the only link: 0.32,
    2.57 or 27.5 on one panel as the cohort's level moved, now 0.38 throughout. Such a
    replicate averages the treated observations it can link, and a new warning counts these
    replicates, because the SE can then be too small or too large.
- **Replicate-weight standard errors in `ImputationDiD` and `TwoStageDiD` tables**. A
  replicate that could not estimate one row (for example, because it removes a whole
  cohort) was discarded for every row, which made unrelated standard errors too small: on
  one panel, 0.054 instead of 0.232 for event time 0. Every row now uses all replicates. A
  row that some replicate cannot estimate keeps its estimate but has no standard error, and
  a warning names it. A replicate with no weight at all is still dropped, with a warning
  and fewer degrees of freedom.
- **`ImputationDiD` standard errors with very unequal survey weights**. A treated group
  (cohort by event time) with less than about 1e-7 of the total weight was centered at its
  plain mean instead of the weighted Equation 8 mean, and `leave_one_out=True` skipped it.
  `leave_one_out=True` also lost precision when one unit had nearly all of a group's weight
  (17.76 instead of 10.00 in a small example). There was no warning.
- **`ImputationDiD` and `TwoStageDiD` with covariates when no untreated observation has
  positive survey weight** raised "Weights sum to zero". They now report it as they do
  without covariates: NaN with a warning, or the rank-condition error under `"error"`.
  `TwoStageDiD` event-study and cohort tables no longer raise when only always-treated
  units have positive weight.
- **`TwoStageDiD` survey standard errors with zero-weight units**. A zero-weight unit erased
  the first-stage correction of every weighted unit in its PSU, with no warning. Analytical
  and bootstrap SEs were affected: with one such unit in every PSU, 0.065 instead of 0.112.
  They now equal those of the same data without the zero-weight units, when every PSU keeps
  a weighted unit.
- **`TwoStageDiD` survey bootstrap with always-treated units** no longer fails and falls
  back to analytical inference (with a "Bootstrap failed" warning).
- **`TwoStageDiD` bootstrap intervals and p-values with `bootstrap_weights="mammen"`** were
  mirrored around the estimate, with or without a survey design. Mammen multipliers are
  skewed, and the scores they multiply had the opposite sign. In a two-period example with
  one large effect, the 95% interval was [-0.68, 2.12] (p = 0.45) and is now [-0.12, 2.68]
  (p = 0.27), as in `ImputationDiD`. Standard errors do not change. With the symmetric
  weights, intervals at a fixed seed move within simulation error.
- **`TwoStageDiD` bootstrap inference for leads (`pretrends=True`) when no treated effect is
  identified**. The bootstrap was skipped with no warning, and the leads had analytical
  inference. They are now bootstrapped; the overall ATT and its inference stay NaN.

### Changed
- **`rank_deficient_action="silent"` in `TwoStageDiD`** now also silences the second-stage
  warnings about observations that cannot be imputed and about event times or cohorts
  left with none. The Proposition 5 warning (no never-treated units) still shows.
- **Fewer "falling back to sparse LSMR" warnings** in `ImputationDiD` and `TwoStageDiD`: a
  unit or period effect that the untreated observations do not identify no longer triggers
  the fallback. Standard errors on those panels agree with the previous ones to about 1e-10.

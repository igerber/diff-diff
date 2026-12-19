### Fixed
- **Missing outcomes in `CallawaySantAnna` and `DMLDiD` now mean "unobserved"
  (input contract IC-03)**: without a survey design, a unit with no observed
  outcome in any period (with `panel=False`, a row whose outcome is missing)
  leaves the estimation sample, so the fit equals the same fit with those rows
  absent when every period keeps an observed outcome (a period with none stays
  on the time axis; see Behavioral Changes). Before this, such units and rows stayed in the cohort masses, the
  aggregation weights, the jackknife deletion units and the counts:
  - `CallawaySantAnna(panel=False)` left a whole (group, time) cell `NaN` for
    one missing outcome, moving the overall ATT (129.81 against 113.94 without
    the row in the reported case);
  - `DMLDiD(panel=False)` and `CallawaySantAnna(cluster=...)` gave point
    estimates that differed from the fit without the rows;
  - aggregated standard errors, `n_obs`, `n_treated_units` and
    `n_control_units` counted units with no observed outcome.
- **`CallawaySantAnna` repeated cross-sections no longer report a falsely
  small standard error when a treated or comparison group of a (group, time)
  cell has a single observation.** That group's sampling variance dropped out
  of the influence function (a group of 100/100/100/1 rows reported 0.17
  against a true 1.02, silently). The cell keeps its point estimate; its
  inference, and that of every aggregate over it, is `NaN`, with a warning,
  and its event-study horizon leaves the event-study covariance. The cluster
  jackknife builds its SEs from refits and is outside this rule. With covariates, `estimation_method="dr"`
  (and `"reg"` for the comparison groups) leaves a cell whose regression group
  has fewer (positive-weight) observations than parameters unestimated
  instead of aborting the fit. A covariate outcome regression (the comparison
  groups for `"reg"`, all four groups for `"dr"`) that fits one of its rows
  exactly (leverage 1), which a missing outcome could newly cause, is treated
  like a single-observation group: the cell keeps its point estimate, and its
  analytical and multiplier-bootstrap inference is `NaN`, with the warning.
  Two comparison rows left for a two-parameter regression had reported an SE
  of 0.04 (`"reg"`), against 0.40 from `"ipw"` on the same data, silently.
  Under `cluster=` or a survey design with PSUs, the same holds for a group
  whose positive-weight rows all sit in one cluster, and for an outcome
  regression that absorbs a cluster's level (its column space contains a vector
  confined to one cluster, e.g. a covariate constant within clusters with two
  comparison clusters): a missing outcome that left every observed comparison
  row in one cluster had reported an SE of 0.022 against a sampling SD of 0.95,
  silently. This also flags a treated cohort that sits in one cluster, and
  covariates that encode cluster membership (state dummies with
  `cluster="state"`) flag every cell they enter. Strata of zero design variance
  (certainty, full census) are exempt.

### Behavioral Changes
- **`n_obs` counts rows with an observed outcome** on `CallawaySantAnna` and
  `DMLDiD` fits, survey designs included. Without a survey design the unit
  counts are those of the estimation sample.
- **The time axis is the input's.** A period with no observed outcome stays on
  the grid; the (group, time) cells whose `t` or base period it is are not
  estimated, with the existing warning, and no other cell's base period moves.
  R `did` drops such a period instead (documented in REGISTRY.md as a
  deviation). `DMLDiD`'s cross-fitting folds depend on the calendar, so its
  other cells keep their base periods but can differ in value from a fit
  with the period removed. `CallawaySantAnna(allow_unbalanced_panel=True)` on unbalanced
  data keeps dropping every missing-outcome row, as R does.
- **A universal base period with no observed outcome is refused.** With
  `base_period="universal"`, `CallawaySantAnna` and `DMLDiD` raise
  `ValueError` when none of a cohort's units has an observed outcome at its
  base period, whether those outcomes are missing or the rows are absent, so
  data with no missing value can be refused too (every route, including
  `allow_unbalanced_panel=True`, and survey designs, where only outcomes with
  a positive weight count and a cohort outside the domain is not checked). A delete-one refit of
  the `CallawaySantAnna` jackknife leaves such a cohort out instead, so the
  other cohorts keep their jackknife standard errors. Before this, the cohort's zero reference
  cell entered the event study with the cohort's full weight and silently
  diluted any other cohort's estimate at that event time (an estimate of 4.09
  was reported as 2.05). `base_period="varying"` leaves the cells that need
  such a period unestimated, with a warning.
- **A cohort with no estimated cell gets no universal-base reference cell.**
  With `base_period="universal"`, when none of a cohort's ATT(g,t) cells can
  be estimated although its own units are observed at its base (for example,
  no comparison unit is observed there, or `control_group="not_yet_treated"`
  leaves the last cohort without a comparison group), `CallawaySantAnna` and
  `DMLDiD` leave its zero reference cell out of the group-time effects and the
  event study, with a warning naming the cohort. Before this, that zero
  entered the event study with the cohort's full weight and silently diluted
  another cohort's estimate at the same event time (an estimate of 2.11 was
  reported as 1.05), as R `did`'s `aggte(type="dynamic", na.rm=TRUE)` does
  (documented in REGISTRY.md as a deviation). An event-study horizon whose only cell was such a reference no
  longer has a row, and `reference_event_times` lists only the kept
  references.
- **The `CallawaySantAnna` cluster jackknife warns when a deletion moves a base
  period.** Deleting the only cluster with rows at some period drops that
  period from the delete-one refit, so cells whose base it was are measured
  against an earlier period in that replicate. This happened silently before
  when the set of estimable cells did not change. Standard errors are
  unchanged, except that a cell which became a replicate's reference cell
  (0 by construction) now gets a `NaN` standard error instead of reading that
  0 as an estimate; an event-study horizon that mixes it with another
  cohort's cell still uses the replicate as it is. For the same reason, jackknife standard errors can differ from
  the fit without unobserved rows when one cluster holds every observed
  outcome of a period.
- **Units with no observed outcome no longer count anywhere** (no survey
  design): they are not jackknife deletion units, a `cluster=` cluster made
  only of them leaves the cluster count, a cohort with no observed unit has no
  cells, and never-treated units with no observed outcome no longer satisfy
  `control_group="never_treated"` (the refusal now says so). A panel whose
  only gaps were such units now passes the balance check of `attgt_weights()`
  and, with `cluster=`, the treated-mass check of `aggregate("total")`.
- **The cluster ID of rows that leave the sample is not checked** (missing, or
  varying within the unit), as on the `allow_unbalanced_panel=True` route.
- **Survey-design fits are otherwise unchanged** apart from `n_obs` (and the
  universal-base refusal, the single-observation guard and the reference-cell
  rule above): units with no
  observed outcome still count in the cohort masses and the unit counts, and
  the missing-outcome warning now says the aggregated estimates and standard
  errors may be wrong. The survey case is tracked for a follow-up.

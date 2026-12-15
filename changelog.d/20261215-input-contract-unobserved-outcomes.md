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
  `ValueError` when a cohort's base period has no observed outcome (every
  route, survey designs included, where only outcomes with a positive weight
  count and a cohort outside the domain is not checked). A delete-one refit of
  the `CallawaySantAnna` jackknife leaves such a cohort out instead, so the
  other cohorts keep their jackknife standard errors. Before this, the cohort's zero reference
  cell entered the event study with the cohort's full weight and silently
  diluted any other cohort's estimate at that event time (an estimate of 4.09
  was reported as 2.05). `base_period="varying"` leaves the cells that need
  such a period unestimated, with a warning.
- **The `CallawaySantAnna` cluster jackknife warns when a deletion moves a base
  period.** Deleting the only cluster with rows at some period drops that
  period from the delete-one refit, so cells whose base it was are measured
  against an earlier period in that replicate. This happened silently before
  when the set of estimable cells did not change; standard errors are
  unchanged. For the same reason, jackknife standard errors can differ from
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
  universal-base refusal above): units with no
  observed outcome still count in the cohort masses and the unit counts, and
  the missing-outcome warning now says the aggregated estimates and standard
  errors may be wrong. The survey case is tracked for a follow-up.

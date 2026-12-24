### Fixed
- **A data column named like an internal working column no longer changes
  the result**: many fits and diagnostics added working columns under fixed
  names (`_never_treated`, `_rel_time`, `_y_tilde`, `_tau_hat`, `_lead_{h}`,
  dCDH's `_w_` / `y_gt` / `w_gt`, LWDiD's `_lwdid_season`, and others) to a
  frame that still held the user's columns. A user column with the same name,
  in any role or as an unused extra column, was overwritten or read in place of
  the working column. The fit then returned a wrong estimate, standard error or
  diagnostic with no message, or failed with an unrelated error. Examples:
  `TwoStageDiD` with a covariate named `_y_tilde` reported a standard error of
  0; survey-weighted `ChaisemartinDHaultfoeuille` with a control named `_w_`
  reported a different ATT; `LWDiD(rolling="demeanq")` changed its ATT when the
  data merely contained a column named `_lwdid_season`. Each working column now
  keeps its usual name unless the data already uses it, and then takes the name
  with `_` appended (repeated until the name is free). Results for data that
  does not use these names are unchanged. Not yet fixed: `SunAbraham` still
  overwrites a column named `_never_treated` or `_rel_time` (any role); that
  collision is tracked in #1088. Fixes #1048.
  - Tables returned to users that add fixed column names to the user's own
    columns (`treatment_effects` of `ImputationDiD` / `TwoStageDiD`,
    `StackedDiD.stacked_data`, the dCDH TWFE weights table and
    `twowayfeweights()`, `aggregate_survey()`, `aggregate_to_cohorts()`)
    follow the same rule: a fixed column whose name the table already holds
    takes the name with `_` appended.
  - The documented refusals stay as they were: reserved covariate names
    (`validate_covariate_names`), LWDiD's reserved internal columns, LPDiD's
    `_*` / `horizon` names, `_placebo_post` in the placebo tests, and
    `diagnose_design`'s `_placebo_*` columns still raise a `ValueError` that
    names the column.
  - A column argument that names a column the data does not hold never
    resolves to a working column (whose free name it may equal): the fits
    and diagnostics that add working columns check every declared column
    on the caller's data first and raise a `ValueError` naming it. Static
    `TwoWayFixedEffects` (outcome, treatment, post, covariates, cluster),
    `TwoStageDiD` / `ImputationDiD` / `EfficientDiD` (cluster), the placebo
    tests (including a `cluster` passed on to the estimator) and
    `check_parallel_trends_robust()` / `equivalence_test_trends()` now
    raise this error up front; `run_all_placebo_tests()` raises it instead
    of recording an error dict per test. `SurveyDesign.subpopulation()`
    names its weight column so that it is never the name of a declared
    design field.

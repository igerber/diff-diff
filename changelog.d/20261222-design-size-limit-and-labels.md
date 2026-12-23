### Behavioral Changes
- **`diagnose_design` size check: a limit of `1.5 * alpha`**: a no-effect run now
  passes when its rejection rate is at most `max(1.5 * alpha, alpha + 1.96 *
  sqrt(alpha * (1 - alpha) / R))`. The second term alone shrank toward `alpha`
  as `R` grew, so a candidate whose true size was a little above `alpha` failed
  more often the more replicates were run (at 500 replicates a true size of
  6.4% failed 32% of the time; it now fails 16% of the time, and 2% at 2,000).
  The floor binds from 292 scored replicates at `alpha = 0.05` (7.5%); below
  that the limit is unchanged. The same limit applies to both checks of
  declared treated units and to the planned rows of `HonestDiD.power_by_M`.
  The summaries print each no-effect rate over independent draws with its 95%
  range, and a diagnosis stores the limits its verdicts used (one pickled by an
  earlier version shows its verdicts without limits). A lock records its
  verdict as before and prints the rate with its range.
- **Declared treated units refuse `alpha` of 1/3 or more**: the placebo-date
  bound is never below `1.5 * alpha`, so from 1/3 it would fail every rate.
  `diagnose_design(treated_units=...)` refused `alpha >= 0.5` before; it now
  also refuses `[1/3, 0.5)`. `HonestDiD.power_by_M` on a placebo event study of
  declared units refused no `alpha` and withheld every row with a warning; it
  now raises for `alpha >= 1/3`. `lock(data=...)` refuses to rerun a
  declared-units diagnosis of an earlier version made at such an `alpha`,
  instead of asking for more periods.
- **Design stage reads time and cohort labels through the shared input
  check**: `diagnose_design`, `lock(data=...)`, `DesignLock.fit` and
  `DesignLock.reconcile` (cohort path) now apply the input contract's label
  clauses the estimators apply (IC-10 to IC-13, IC-15, IC-19), with the shared
  messages. An `object` column of whole-number cohorts, which
  `CallawaySantAnna` fits, is accepted (it raised or deviated). A fractional
  cohort or an infinite period, which the locked estimator refuses, is now
  refused by `DesignLock.fit` under its own name and reported as a deviation by
  `reconcile` (it matched). `diagnose_design` refuses a fractional calendar,
  one spanning `2**53` or more, and a fractional or `bool` `first_treat`, and
  raises `TypeError` (not `ValueError`) for a non-numeric calendar. A
  run-end-encoded integer calendar, and a `float16` one of whole numbers, is
  diagnosed, locked, fitted and reconciled on every lock path, the
  treatment/post path of `DifferenceInDifferences` and `TwoWayFixedEffects`
  included. A column name (a column role, or a column name the lock recorded
  for its fingerprint, covariates included) that pandas and the lock's fingerprint resolve
  to different columns (a `str` enum label beside a label that prints as the
  name) is refused by `diagnose_design`, `lock(data=...)` and `DesignLock.fit`, and deviates in `reconcile`; both
  reported `match` before, although the fit and the check read different
  columns.

### Documentation
- REGISTRY `DesignDiagnosis` and `HonestDiD` notes state the new limit, the
  95% range, the `alpha` refusal and the shared label check; the evidence
  that the limit changes was rerun (`benchmarks/data/design_lock_rerun.json`
  scenario S5, `placebo_dates_size_check.json`,
  `sensitivity_planning_check.json`).

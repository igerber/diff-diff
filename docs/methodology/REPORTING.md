# Reporting

This document records the methodology choices embedded in
`BusinessReport` and `DiagnosticReport` — the convenience layer that
produces plain-English stakeholder narratives from a diff-diff estimator result (every scalar estimator result except the three rejected by type: `EventStudyResults` surfaces, `DurationDiDResults` and `ForecastedTreatmentEffectsResults` — see the constructor rejection branches).

Methodology for estimators lives in `REGISTRY.md`. This file is the
single source for reporting-layer decisions; `REGISTRY.md` cross-links
here rather than duplicating content.

## Module

- `diff_diff/business_report.py` — `BusinessReport`, `BusinessContext`.
- `diff_diff/diagnostic_report.py` — `DiagnosticReport`,
  `DiagnosticReportResults`.

Both modules dispatch by `type(results).__name__` lookup to avoid
circular imports across the result classes named in `_APPLICABILITY` / the per-class handlers. `DurationDiDResults` (Deaner & Ku 2026) is rejected by type: its identification is an untreated-hazard restriction on an absorbing outcome, so the mean-outcome parallel-trends battery and narrative do not apply — use `results.summary()`, `results.pretest` and `results.aggregate("event_study")`; admission is tracked in `TODO.md`. `ForecastedTreatmentEffectsResults` is rejected by type as well: the method has no untreated group, so there are no parallel trends to describe — use `results.summary()` and `practitioner_next_steps(results)`. They do no estimator
fitting; every effect, SE, p-value, CI, and sensitivity bound is
either read from the fitted result, derived from the result's own
post-fit `aggregate('event_study')` surface, or produced by an
existing diff-diff utility (`compute_honest_did`,
`HonestDiD.sensitivity_analysis`, `BaconDecomposition`,
`check_parallel_trends`, `compute_pretrends_power`). The post-fit
derivation is the one report-layer data source beyond direct reads:
when a fit's raw `event_study_effects` field is absent (every analytic
CS/DMLDiD/EfficientDiD/ImputationDiD/TwoStageDiD/ContinuousDiD fit since
the 4.0 removal of the fit-time `aggregate=` keyword), `DiagnosticReport` resolves
`results.aggregate('event_study')` once (cached) and consumes the
returned `EventStudyResults` container, where applicable per
estimator: CallawaySantAnna and DMLDiD for parallel_trends /
pretrends_power / sensitivity (DMLDiD ALWAYS derives — it never
populates a fit-time surface by design), ImputationDiD and TwoStageDiD
for parallel_trends (`pretrends=True` fits) and heterogeneity,
ContinuousDiD for heterogeneity. StackedDiD, SunAbraham, and dCDH never reach the
derived route (raw surface always populated, or the
`placebo_event_study` branch). For CS the derivation is an
influence-kit recompute; ImputationDiD's
kit is a panel-backed Theorem-3 recompute from the retained working
panel, and TwoStageDiD's runs a fresh Stage-2 OLS + GMM sandwich over
a retained frame copy (ledger rows M-021/M-022) — so those two
producers DO recompute variance from their retained kits, exactly as
their own post-fit `aggregate()` does. Bootstrapped CS fits derive
successfully too: `aggregate('event_study')` replays the fit-time
multiplier bootstrap (percentile inference; the derived container
carries the covariance of the bootstrap draws as `vcov`, whose
diagonal is the bootstrap SEs squared, so parallel_trends takes the
joint-Wald path and pretrends_power/sensitivity the full covariance -
the Bonferroni and diagonal fallbacks remain for fits where no
bootstrap covariance is stored, e.g. `n_bootstrap` at or below the
number of event times - and the replay's re-emitted fit-time warnings
are recorded and republished per section). Bootstrapped ImputationDiD /
TwoStageDiD / ContinuousDiD fits are HYBRIDS since 4.0 (PR 3c): they
materialize the percentile event-study (and group) surface at fit into
the raw fields, so the report reads those directly (raw-field
precedence) rather than deriving. Only kit-less/legacy-pickle fits,
backend-mismatched CS bootstrap replays, and bootstrapped hybrid fits
whose surface could not be materialized (fail-soft cleared, the relay
raises) still skip: the derivation exception is caught and surfaced as
an explicit per-check skip reason, never substituted with analytical
numbers. The raw field, when present — including the
requested-but-empty `{}` sentinel, which now arises only from producers
that materialize at fit (StackedDiD, SunAbraham, the bootstrapped
hybrids; always `balance_e=None`) — always takes precedence and is
never re-derived. When the caller
passes the raw panel + column kwargs, `DiagnosticReport` may call
those utilities on the supplied data (2x2 PT via
`check_parallel_trends`, Goodman-Bacon decomposition via
`BaconDecomposition`, and the EfficientDiD Hausman PT-All vs PT-Post
pretest via `EfficientDiD.hausman_pretest`).

When a result object says why it withholds the headline's standard error
(`ChaisemartinDHaultfoeuille`: groups alone in their cohort carry too much of
the variance), `headline_metric` (`DiagnosticReport`) and `headline`
(`BusinessReport`) carry the reason as `inference_withheld_reason`, the prose
states it with the estimate, and `BusinessReport` adds the caveat
`inference_withheld`. Placebos without a standard error for the same reason
give the pre-trend verdict `inconclusive` with `withheld_reason`, never a pass.

The `design_effect` section of `DiagnosticReport.to_dict()` is a
read-only surface: it echoes `survey_metadata.design_effect` and
`effective_n` from the fitted result along with a `band_label` enum
classifying the deviation from 1. The enum values are:

- `"improves_precision"` for `deff < 0.95` (effective N is LARGER
  than nominal N — a precision-improving design);
- `"trivial"` for `0.95 <= deff < 1.05` (effectively no effect on
  inference);
- `"slightly_reduces"` for `1.05 <= deff < 2`;
- `"materially_reduces"` for `2 <= deff < 5`;
- `"large_warning"` for `deff >= 5`;
- `None` when `deff` is missing or non-finite.

The section does not call `compute_deff_diagnostics` (that helper
needs per-fit internals the result objects do not expose). The report layer **does** compose a few
cross-period summary statistics from per-period inputs already
produced by the estimator — specifically the joint-Wald / Bonferroni
pre-trends p-value from pre-period event-study coefficients (see
`_pt_event_study`), the MDV-to-ATT ratio for power-tier selection,
and the heterogeneity dispersion block (CV / range / sign-
consistency over post-treatment group / event-study / group-time
effects, pre-period and reference-marker rows excluded). These are
reporting-layer aggregations of inputs already in the result object,
not new inference.

## Target parameter

The BusinessReport and DiagnosticReport schemas both carry a
top-level `target_parameter` block that names what scalar the
headline number actually represents. The dispatched result classes have
meaningfully different estimands — a stakeholder reading
`att = -0.0214` on a Callaway-Sant'Anna fit cannot tell
whether that is the simple-weighted average across `ATT(g,t)`
cells, an event-study-weighted aggregate, or a group-weighted
aggregate. Baker et al. (2025) Step 2 is "Define the target
parameter"; BR/DR does that work for the user.

Schema shape:

```json
"target_parameter": {
  "name": "overall ATT (cohort-size-weighted average of ATT(g,t))",
  "definition": "A cohort-size-weighted average of group-time ATTs ...",
  "aggregation": "simple",
  "headline_attribute": "att",
  "reference": "Callaway & Sant'Anna (2021); REGISTRY.md Sec. CallawaySantAnna"
}
```

Field semantics:

- `name` — short stakeholder-facing name. Rendered verbatim in
  BR's summary paragraph and DR's overall-interpretation
  paragraph. Always non-empty.
- `definition` — plain-English description of what the scalar is
  and how it is aggregated. Rendered in BR's and DR's full-report
  markdown (under "## Target Parameter") but omitted from the
  summary paragraph so stakeholder prose stays within the 6-10-
  sentence target.
- `aggregation` — machine-readable tag dispatching agents can
  branch on. Complete enumeration per estimator:
  - `"did_or_twfe"` (DiDResults / TwoWayFixedEffects both route here — neutral tag; ambiguous at the result-class level until estimator provenance is persisted)
  - `"event_study"` (the removed MultiPeriodDiDResults, through 3.x; since 4.0
    `EventStudyResults` surfaces - the TWFE event-study mode's output - are
    rejected by type pending admission, TODO.md)
  - `"simple"` (CallawaySantAnna / DMLDiD / Imputation / TwoStage / Wooldridge)
  - `"iw"` (SunAbraham)
  - `"stacked"` (StackedDiD)
  - `"pt_all_combined"` / `"pt_post_single_baseline"` (EfficientDiD
    branched on `pt_assumption`)
  - `"dose_overall"` (ContinuousDiD)
  - `"ddd"` / `"staggered_ddd"` (TripleDifference / StaggeredTripleDiff)
  - `"spillover"` (SpilloverDiD — Butts 2021 total effect on the treated `tau_total`, identified off far-away controls; headline `att`)
  - dCDH dynamic branches follow the exact `att`
    contract: `"M"` / `"M_x"` / `"M_fd"` / `"M_x_fd"` for
    `L_max=None`; `"DID_1"` / `"DID_1_x"` / `"DID_1_fd"` /
    `"DID_1_x_fd"` for `L_max=1`; `"delta"` / `"delta_x"` for
    `L_max>=2` without trend suppression; and
    `"no_scalar_headline"` when `trends_linear=True` AND
    `L_max>=2` (the scalar is intentionally NaN).
  - `"synthetic"` (SyntheticDiD) / `"factor_model"` (TROP) /
    `"twfe"` (BaconDecomposition read-out) / `"unknown"` (default
    fallback).
- `headline_attribute` — the raw result attribute the scalar
  comes from (`"att"` for every estimator container since the 4.0
  storage flip, rows M-050..M-058, and - since the item-6 container
  unification retired `StaggeredTripleDiffResults` - for both
  `TripleDifferenceResults` designs; `"twfe_estimate"` for the BaconDecomposition read-out;
  `"avg_att"` left with the removed MultiPeriodDiDResults at 4.0), OR `None` when `aggregation ==
  "no_scalar_headline"` (the dCDH `trends_linear=True,
  L_max>=2` branch where `att` is intentionally NaN by
  design). Agents dispatching on this field must handle `None` by
  inspecting `headline.reason` (BR) / `headline_metric.reason`
  (DR), which distinguishes two subcases:

  - **Populated-surface subcase** (per-horizon
    `linear_trends_effects` dict is non-empty): `reason`
    directs callers to `results.linear_trends_effects[l]` for
    per-horizon cumulated level effects.
  - **Empty-surface subcase** (`linear_trends_effects is None`
    because no horizons survived estimation): `reason` names
    the empty state explicitly and directs callers toward
    re-fit remediation (larger `L_max` or
    `trends_linear=False`) rather than a nonexistent dict. The
    dCDH native estimand label is also branched — on this
    subcase `_estimand_label()` returns
    `DID^{fd}_l (no cumulated level effects survived estimation)`
    (or `DID^{X,fd}_l (...)` when covariates are active).

  Different result classes use different attribute names; agents
  that want to re-read the raw value can dispatch on
  `headline_attribute`.
- `reference` — one-line citation pointer to the canonical paper
  and the REGISTRY.md section.

Per-estimator dispatch lives in
`diff_diff/_reporting_helpers.py::describe_target_parameter`. Each
branch is sourced from the corresponding estimator's section in
REGISTRY.md; new result classes must add an explicit branch (the
exhaustiveness test `TestTargetParameterCoversEveryResultClass`
locks this in).

A few branches read fit-time config from the result object:

- `EfficientDiDResults.pt_assumption`: `"all"` (over-identified
  combined) vs `"post"` (just-identified single-baseline) branches
  `aggregation` between `"pt_all_combined"` and
  `"pt_post_single_baseline"`.
- `StackedDiDResults.control_group`: `"never_treated"` /
  `"strict"` / `"not_yet_treated"` varies the `definition` clause
  describing which units qualify as controls.
- `ChaisemartinDHaultfoeuilleResults.L_max` +
  `covariate_residuals` + `linear_trends_effects`: branches the
  dCDH estimand tag per the exact `att` contract in
  `chaisemartin_dhaultfoeuille.py:2602-2634` and
  `chaisemartin_dhaultfoeuille.py:2828-2834`:
  - `L_max=None` → `DID_M` (Phase 1 per-period aggregate;
    `aggregation="M"`).
  - `L_max=1` → `DID_1` (single-horizon per-group estimand,
    Equation 3 of the dynamic companion paper;
    `aggregation="DID_1"`).
  - `L_max>=2` → cost-benefit `delta` (Lemma 4 cross-horizon
    aggregate; `aggregation="delta"`).
  - `trends_linear=True` AND `L_max>=2` → `att` is
    intentionally NaN (no scalar aggregate; per-horizon level
    effects live on `results.linear_trends_effects[l]`).
    `aggregation="no_scalar_headline"` and
    `headline_attribute` is `None`.

  Covariates (`has_controls`) and/or linear trends
  (`has_trends`, when `L_max < 2`) add `_x` / `_fd` /
  `_x_fd` suffixes to the `aggregation` tag and the
  corresponding `^X` / `^{fd}` / `^{X,fd}` superscripts to the
  `name` (e.g. `DID^X_1`, `delta^X`, `DID^{fd}_M`), matching the
  result class's own `_estimand_label()` helper at
  `chaisemartin_dhaultfoeuille_results.py:454-490`.

A few branches emit a fixed tag regardless of fit-time config —
notably `CallawaySantAnna`, `ImputationDiD`, `TwoStageDiD`, and
`WooldridgeDiD`. For these estimators the `att`
scalar is ALWAYS the simple weighted
aggregation; post-fit `results.aggregate()` (the successor to the
deprecated fit-time `aggregate` kwarg, rows M-020..M-027) returns
the horizon / group tables without changing the headline scalar —
and `DiagnosticReport` now consumes those post-fit tables
internally for its event-study-gated checks when the raw fields are
absent. Disambiguating those tables in prose is
tracked under BR/DR gap #9 (per-cohort narrative rendering).

`ContinuousDiDResults` emits a single `"dose_overall"` tag with a
disjunctive definition (`ATT^loc` under PT; `ATT^glob` under
SPT) because the PT-vs-SPT regime is a user-level assumption, not
a library setting.

## Design reconciliation

Both reports accept `design_reconciliation=`: a `DesignReconciliationResults`
from `DesignLock.fit` (the lock fitted the analysis itself) or from
`DesignLock.reconcile(..., results=...)` (the analyst declared the estimator,
column names and `fit()` keywords). See `REGISTRY.md` `## DesignDiagnosis` for
what is reconciled.

- **Input contract.** The object must be a `DesignReconciliationResults`
  (`TypeError` otherwise) whose `results` is the very results object passed to
  the report (`ValueError` otherwise, including a reconciliation made without
  `results=`). Without that identity the report could not tell which fit the
  status describes.
- **Not a check.** The reports cannot compute a reconciliation (they hold the
  fitted results, not the estimator instance or the fit's column names), so it
  is not in the check battery: no `run_*` flag, no `precomputed` key, no entry
  in `skipped` or `applicable_checks`.
- **Schema.** Top-level key `design_reconciliation` in both `to_dict()`
  schemas, `None` unless the keyword was passed:

  ```
  {"status": "match" | "deviates",
   "choices_status": "match" | "deviates" | "not_checked",
   "design_status": "match" | "deviates" | "not_checked",
   "design_differences": [{"item"[, "locked", "realized"][, "explained"]}, ...],
   "declared": bool,
   "label": str, "lock_sha256": str,
   "n_checks": int, "n_match": int, "n_deviates": int, "n_not_checked": int,
   "deviations": [{"item", "locked", "realized"}, ...],
   "not_checked": [item, ...]}
  ```
- **Wording.** One sentence, shared by both reports (`summary()` and a
  `## Design Reconciliation` section of `full_report()`):
  - fitted, match: "The analysis was fitted from design lock '<label>' and
    agrees with it on all <n> checks that were run."
  - declared, match: "As declared to reconcile(), the analysis agrees with
    design lock '<label>' on all <n> checks that were run."
  - only the analyst's choices deviate (estimator, settings, columns, alpha):
    the same two openings with "deviates from it on <k> of <n> checks
    that were run: <first three items> and <m> more".
  - only the data or the realized design deviate: "The analysis was fitted from
    design lock '<label>' with the locked estimator, settings and columns."
    (declared: "As declared to reconcile(), the analysis uses the estimator,
    settings and columns of design lock '<label>'."), then the differences.
  - both deviate: "The analysis was fitted from design lock '<label>' but
    deviates from its choices in: <items>." (declared: "As declared to
    reconcile(), the analysis deviates from the choices of design lock
    '<label>' in: <items>."), then the differences.
  - the differences: "Its data differ from the diagnosed panel in: <item>
    (<realized>, diagnosed <locked>), ..." for values that were compared, and
    "Not matching the lock for a reason that `DesignLock.reconcile` gives:
    <items>." for items whose check ended in a text (`explained`: a column that
    cannot be read, another calendar, a cohort that the fit left out). Three
    items each, "and <m> more". `FitLedger.report(lock=)` uses the same wording
    and lists all items.
  - A block that an older version saved has no `choices_status`,
    `design_status` or `design_differences`; it keeps the sentence for
    choices, whatever deviates.
  - "<m> checks were not run." is appended when some were not, and "The lock
    does not record when it was made." always.
- **`BusinessReport`.** It forwards the keyword to the `DiagnosticReport` it
  builds. Caveat topics: `design_deviation` (severity `warning`) when the status
  is `deviates`, `design_not_checked` (severity `info`) when it is `match` and
  some checks were not run. The summary states a deviation once, through the
  sentence, so the summary's "Caveat:" line skips the `design_deviation` topic.

- **Note:** The reports never call an analysis "pre-specified". A design lock
  does not record when it was made, so `match` shows only that the analysis
  agrees with the lock on the checks that were run. A deviation is named, not
  graded, in line with the no-pass/fail rule below.
- **Note:** `BusinessReport` takes the block from its own keyword only. A block
  carried by a supplied `diagnostics=` object (a `DiagnosticReport` or a
  `DiagnosticReportResults`) is never lifted into BusinessReport's top-level
  block, caveats or prose, because nothing ties that object to the results
  BusinessReport was given; the rule is the same for both accepted types. The
  nested `diagnostics` block is passed through unchanged, so the supplied
  diagnostics' own sentence can appear inside it. When the keyword is passed as
  well, the two must describe the same reconciliation (`ValueError` otherwise).
- **Note:** The block's `status` uses the reconcile vocabulary (`match` /
  `deviates`). It is a new closed enum on a new key, not a check-section status,
  and adds no value to the check-status enum covered by the schema stability
  policy below; the key itself is additive, so neither schema version changes.

## Design deviations

- **Note:** No hard pass/fail gates. `DiagnosticReport` does not produce
  a traffic-light verdict. Severity is conveyed through natural-language
  phrasing ("robust", "fragile", "material share"). This is an explicit
  deviation from the strategy document's Gap 4 ("traffic-light
  assessment (green/yellow/red)"); the choice is motivated by the
  well-known risk of naive thresholds producing false confidence. A
  `ConservativeThresholds` opt-in layer remains available as a future
  addition if practitioner demand materialises.

- **Note:** The HonestDiD tiers (breakdown value below 0.5, below 1, 1 or
  more) and the "x the pre-period variation" phrasing apply to
  `method="relative_magnitude"` only, whose `M` is that multiple. A smoothness
  `M` is in the outcome's units, and a combined `M` is a multiple of the largest
  pre-period second difference, for which no tiers are defined. For
  these methods the reports give the breakdown value without a tier:
  `conclusion` is `"fragile"` only when it is 0, and `"robust_to_M_<value>"`
  otherwise.

- **Note:** HonestDiD's default target weights the post-treatment event times
  equally, which is not the headline of most staggered fits. When the two
  estimates differ, the sensitivity block has `target_is_headline=False`, the
  sentences name the target and its estimate, and BR's
  `headline["breakdown_M"]` is `None`.
- **Note:** When HonestDiD leaves out a post-treatment event time that has an
  estimate (it has no standard error, or lies behind such a horizon in a
  Chaisemartin-D'Haultfoeuille fit), the `sensitivity` block of both schemas has
  the additive keys `event_times_used` and `event_times_left_out` (absent
  otherwise), one sentence names both (`target_label` says which of the effects
  kept is bounded), and `target_is_headline` is `False`
  whether or not the two estimates differ, because the headline averages over
  the event times left out too. The exception is a supplied analysis of another
  fit that leaves out only event times the reported fit does not have: it is the
  headline if both the estimates and their standard errors agree.

- **Note:** Placebo battery is opt-in (`run_placebo=False` by default).
  `run_all_placebo_tests` on a typical panel (500 permutations times one
  DiD fit per permutation) adds tens of seconds of latency, which would
  be surprising as the default on a convenience wrapper. The schema
  reserves the `"placebo"` key; it is always rendered with
  `{"status": "skipped", "reason": "..."}` in MVP so agents parsing the
  schema see a stable shape.

- **Note:** `DiagnosticReport` does not call `check_parallel_trends` on
  event-study or staggered result objects. `check_parallel_trends` in
  `diff_diff/utils.py` assumes a single binary treatment with universal
  pre-periods; for staggered and event-study designs, DR reads the
  pre-period event-study coefficients directly off the fitted result —
  or, when the raw `event_study_effects` field is absent, off the
  internally derived post-fit `aggregate('event_study')` container,
  which carries the same coefficients — and constructs a joint
  Wald statistic (or Bonferroni when `vcov` is missing or the sample is
  small; see the small-sample pre-trend policy below). On
  the derived route the PT / pre-trends-power / sensitivity sections
  carry the additive schema key
  `pre_period_source = "aggregate_event_study"` (raw-field fits omit
  the key, mirroring the `df_denom` additive-key convention), and any
  warnings the kit recompute re-emits are captured and re-published on
  the consuming section's `warnings` list (record-and-republish; never
  swallowed). Event-time labels are never truncated: integer-valued
  horizons key the adapted surface as `int`, fractional horizons (a
  half-step calendar's `e = t - g` in `-1.5, -1.0, -0.5, ...`) stay
  `float`, and the pre/post split compares the numeric value against
  the anticipation-aware boundary - so every pre-period reaches the PT
  family and stays hash-aligned with the covariance index (an earlier
  `int(k)` conversion merged `-0.5` into the treatment horizon and
  silently dropped it; CI review on PR #878). This
  mirrors the guidance in `practitioner._parallel_trends_step(staggered=True)`.

- **Note:** the anticipation-aware pre/post boundary is `-anticipation`
  for producers that label the anticipation periods `[-anticipation, -1]`.
  It is `0` for `WooldridgeDiD` (anticipation cells are placebos) and for
  `SpilloverDiD`, whose event time is already measured from
  `g - anticipation`, so every estimable lead `k < 0` enters the
  parallel-trends family and only `k >= 0` enters post-effect
  heterogeneity. The event-study plot applies the same split for
  `SpilloverDiD` (shared helper `results_base.event_time_post_start`).

- **Note:** Survey-design threading for fit-faithful Bacon replay.
  `DiagnosticReport(survey_design=...)` and
  `BusinessReport(survey_design=...)` accept the original
  `SurveyDesign` object and forward it to
  `BaconDecomposition.fit(survey_design=...)` so the Goodman-Bacon
  decomposition is computed under the same design as the weighted
  estimate. When `survey_metadata` is set but `survey_design` is not
  supplied, Bacon skips with an explicit reason rather than replaying
  an unweighted decomposition for a design that differs from the
  weighted estimate; users can alternatively pass
  `precomputed={'bacon': ...}` with a survey-aware result.

- **Note:** Declared repeated-cross-section fits skip Bacon. Any
  panel-attribute-bearing producer fitted with `panel=False` (DMLDiD
  and CallawaySantAnna alike) skips the Goodman-Bacon check with an
  explicit reason instead of replaying: `BaconDecomposition` on
  one-observation-per-unit data is degenerate (treatment collinear
  with the absorbed unit fixed effects — it returns a meaningless
  `twfe_estimate` of 0.0 rather than raising). The gate sits AFTER the
  precomputed-Bacon passthrough, so `precomputed={'bacon': ...}`
  computed on a real panel stays honored. BusinessReport's DMLDiD
  identification narrative is likewise design-aware: RCS fits cite the
  stationary-sampling Assumption 2.3 and the Case 2 rate package.

- **Note:** DMLDiD bad-control fits (`results.bad_control` set; Caetano,
  Callaway, Payne & Sant'Anna 2026) take a separate identification branch
  in `business_report.py`: the description names parallel trends
  conditional on the covariates AND the bad control's untreated path
  (MP-4, reduced by MP-7) with the bad control's untreated evolution
  identified by covariate unconfoundedness given its pre-treatment value,
  `W` and `Z` (Assumption 6 / MP-5), the panel-only restriction, and
  Assumption 9's product rates; `_references_for(estimator_name, results)`
  appends a second estimator-role citation entry for Caetano et al.
  (2026) after Chang (2020). The target-parameter block (`_reporting_helpers.py`)
  names the Eq. 10 score with the pre-treatment bad control (and the `W`
  list only when non-empty) and its reference string is
  "Caetano et al. (2026); Chang (2020); REGISTRY.md Sec. DMLDiD". The
  practitioner learner-sensitivity snippet carries `bad_control=` /
  `bad_control_covariates=` inside `.fit(` and `control_group=` inside
  `DMLDiD(...)` on such fits.

  The simple 2x2 parallel-trends helper (`utils.check_parallel_trends`)
  is called with `unit=` when `unit` was passed and the data are a panel:
  the group is constant within every unit, and at least half of the units of
  either group are observed in two or more of the pre-periods that both groups
  have. This decides which test fits the data, not whether it can run: a
  panel with one treated unit stays with `unit=` and is `inconclusive`.
  If the fit is clustered by another column than `unit` (`cluster_name` of the
  results, wild cluster bootstrap included), that column is passed as
  `cluster=`. If `data` lack it, or it changes within a unit, the section is
  `inconclusive` with a `reason`; the check does not fall back to clustering
  by unit, which rejects equal trends too often when a cluster shares shocks.
  A panel fit with a Conley variance is `inconclusive` as well: the check
  has no spatial variance. Pass a test of your own as `precomputed`.
  Otherwise (no `unit`, or repeated cross-sections, also when a few IDs occur
  twice) the helper tests the gap between the group means. If `unit` was
  passed, the section's warning says why the data do not look like a panel.
  Its warnings go to the section's `warnings` and to the `BusinessReport`
  caveats; a NaN p-value gives the verdict `inconclusive`.

  The periods it tests come from `pre_periods`, or else from the
  `first_treat` column: the periods before the earliest first treatment of
  any unit, comparison units included, with 0, infinite and missing values
  read as never treated. A row of the treated group without a first
  treatment leaves the start open, so the reports then give no verdict and
  state how many such rows there are. A panel must therefore state it in every
  row of a treated unit. A `DiDResults` does not store when treatment began, and the
  helper's own default (the first half of all periods) can include treated
  periods, so the reports never use it. Without a usable source, or with too
  few periods before treatment, the section has `status="ran"`,
  `verdict="inconclusive"`, `joint_p_value=None` and a `reason`, the prose
  gives that reason, and the parallel-trends step stays in
  `next_steps`. An explicit `pre_periods` wins over `first_treat`; if it holds
  periods from the earliest known first treatment of any unit on, the test uses them as given and both
  reports state a caveat.

  The helper has no survey-aware variant. On a survey-backed `DiDResults` the
  check is skipped **unconditionally**, regardless of whether
  `survey_design` is supplied, because the helper cannot consume the
  design even when it is available. Users must pass
  `precomputed={'parallel_trends': ...}` with a survey-aware pretest
  result to opt in. Event-study PT on staggered estimators is
  unaffected — it reads the weighted pre-period coefficients off the
  fitted result (or off its internally derived post-fit container,
  which carries the same weighted coefficients) and uses the finite-df
  reference described below, so no second replay is needed.

- **Note:** Survey finite-df PT policy. When the fitted result carries
  a finite `survey_metadata.df_survey`, `_pt_event_study` computes
  `F = W / k` (numerator df = k pre-period coefficients) against an
  F(k, df_survey) reference distribution rather than chi-square(k).
  The design-based SE already reflects the effective sample size, so
  the chi-square reference would systematically over-reject under the
  finite-sample correction the SE captures. The schema surfaces the
  survey branch via the `method` suffix `_survey`
  (e.g., `joint_wald_survey`, `joint_wald_event_study_survey`) and
  exposes the denominator df as `df_denom`, so BR / DR prose can flag
  the finite-sample correction rather than silently presenting a
  chi-square-style result. With few PSUs per pre-period the small-sample
  pre-trend policy applies instead. Non-finite `df_survey` (NaN / inf /
  non-positive) falls back to the chi-square path.

- **Note:** Estimator-native validation surfaces are surfaced rather
  than duplicated. `SyntheticDiDResults` routes parallel-trends to
  `pre_treatment_fit` (the shape-only RMSE of the synthetic-control fit on
  the pre-period; the constant level gap is reported separately as
  `pre_treatment_level_gap`), and routes sensitivity to `in_time_placebo()` +
  `sensitivity_to_zeta_omega()`. `TROPResults` surfaces factor-model
  diagnostics (`effective_rank`, `loocv_score`, selected `lambda_*`)
  under `estimator_native_diagnostics`. `SyntheticControlResults`
  routes parallel-trends to the `scm_fit` analogue (`pre_rmspe`,
  verdict `design_enforced_pt`) and surfaces `pre_rmspe`, donor-weight
  concentration, the in-space placebo permutation p-value, the
  ADH-2015 §4 leave-one-out (`leave_one_out`), in-time placebo
  (`in_time_placebo`), regression-weight extrapolation
  (`regression_weights`) and sparse-SC subset-search
  (`sparse_synthetic_control`) blocks, the Firpo-Possebom (2018)
  test-inversion `confidence_set`, and the Chernozhukov-Wüthrich-Zhu
  (2021) `conformal_inference` block (joint / pointwise / average) under
  `estimator_native_diagnostics` — each
  is populated only when the caller has already run the corresponding
  opt-in method (DR never triggers a refit loop implicitly; otherwise a
  `status="not_run"` stub), and it omits HonestDiD-style `sensitivity`
  (significance IS the placebo).
  `EfficientDiDResults` PT runs through `EfficientDiD.hausman_pretest`
  (the estimator's native PT-All vs PT-Post check). Both the automatic and
  precomputed paths record `cohorts_compared`, derive `cohorts_excluded`
  against `results.groups` when available (or preserve an explicit
  `cohorts_excluded` from a replayed schema dict when `results.groups` is
  absent), capture/surface cohort-exclusion warnings in
  `parallel_trends["warnings"]` and DR's top-level `warnings` (and as a
  `hausman_cohorts_excluded` caveat in `BusinessReport`), and name any
  left-out cohorts in rendered DR/BR prose.

- **Note:** Both summaries name PT-All whether or not the Hausman pretest
  rejects it. PT-Post is not tested. A rejection makes the headline tentative
  only for a fit with `pt_assumption="all"`. The `parallel_trends` block carries
  the `pt_assumption` of the fit behind the headline for this check. It is `None`
  when a supplied Hausman result accompanies another estimator's fit; the
  reports then say that the test does not show whether the assumption behind
  the headline fails. It can be weaker than PT-All and stronger than PT-Post,
  as for `CallawaySantAnna` with not-yet-treated controls.

- **Note:** Pre-trends verdict is a three-bin heuristic, not a field
  convention. DR maps the joint p-value as follows:

  - `joint_p >= 0.30` &rarr; `no_detected_violation`.
  - `0.05 <= joint_p < 0.30` &rarr; `some_evidence_against`.
  - `joint_p < 0.05` &rarr; `clear_violation`.

  These thresholds are diff-diff heuristics. The 0.30 upper bound draws
  on equivalence-testing intuition (Rambachan & Roth 2023 discuss the
  limitations of pre-tests). The `no_detected_violation` label
  deliberately avoids "parallel trends hold" language — the test did
  not detect a violation, but pre-trends tests are commonly
  underpowered. See the power-aware phrasing rule below.

- **Note:** Power-aware phrasing for `no_detected_violation`. DR calls
  `compute_pretrends_power(results, violation_type='linear',
  alpha=alpha, target_power=0.80)` for the estimator families that
  ship a `compute_pretrends_power` adapter: `CallawaySantAnnaResults`
  and `SunAbrahamResults` (a SunAbraham fit whose cohorts are normalized
  against different reference periods - `reference_event_times` with
  more than one entry - is refused by the adapter, so the
  `pretrends_power` section reports `status="error"` with that reason;
  the removed `MultiPeriodDiDResults` adapter went
  at 4.0; the TWFE event-study mode's `EventStudyResults` surface is
  rejected by DR pending admission - see
  `_APPLICABILITY["pretrends_power"]` in
  `diff_diff/diagnostic_report.py`). `DMLDiDResults` reaches power via
  the DERIVED route instead: it ships no native adapter (its native
  isinstance route raises on the absent fit-time surface), and DR hands
  `compute_pretrends_power` its admitted `aggregate('event_study')`
  container (M-093 seventh amendment). Other staggered families with
  event-study output (`ImputationDiDResults`, `TwoStageDiDResults`,
  `SpilloverDiDResults`, `StackedDiDResults`, `EfficientDiDResults`,
  `TripleDifferenceResults` (staggered design), `WooldridgeDiDResults`,
  `ChaisemartinDHaultfoeuilleResults`) do not yet have a power
  adapter: the `no_detected_violation` summaries say pre-trends power
  was not assessed (no tier), with the fallback reason recorded in
  `schema["pre_trends"]["power_reason"]` (plain-English explanation)
  while `schema["pre_trends"]["power_status"]` carries the
  machine-readable enum (`"ran"` / `"skipped"` / `"error"` /
  `"not_applicable"`). A precomputed `pretest_form="wald"` result whose
  stored pre-period covariance is numerically singular or invalid (the
  Wald pretest is undefined; power and MDV are NaN) is `"skipped"`, with
  the refusal as the reason. BusinessReport then reads
  `mdv_share_of_att = tier_max_abs_pre_violation / abs(att)` and selects a
  tier (at target power 0.80, `tier_max_abs_pre_violation` equals
  `max_abs_pre_violation`).
  The numerator is the **level-scale max pre-period violation under the
  MDV**, computed as `mdv * max(|violation_weights|)` — NOT the raw `mdv`
  scalar. Post PR-B Step 4, raw `mdv` for `violation_type='linear'` is in
  Roth's γ units (a slope on relative time), so comparing it directly to
  a level-scale `|att|` would mix units on irregular pre-period grids and
  mis-tier the result. The level-scale quantity is exposed via the new
  `PreTrendsPowerResults.max_abs_pre_violation` property and the
  `DiagnosticReport.pretrends_power` block schema field of the same name.
  Tier thresholds:

  - `< 0.25` &rarr; `well_powered` &mdash; "the test has 80% power to
    detect a violation of magnitude M, which is only X% of the
    estimated effect; if a material pre-trend existed, this test would
    likely have caught it."
  - `>= 0.25 and < 1.0` &rarr; `moderately_powered` &mdash; "the test
    is informative but not definitive; see the sensitivity analysis
    below for intervals that allow for violations."
  - `>= 1.0` &rarr; `underpowered` &mdash; "the test has limited
    power &mdash; a non-rejection does not prove the assumption. See
    the HonestDiD sensitivity analysis below for a more reliable
    signal."
  - Power analysis not runnable (or its 80%-power benchmark not
    recomputable) &rarr; tier `unknown`, and the summaries say pre-trends
    power was not assessed, with the same caution that a non-rejection
    does not prove the assumption (before 2026-12 they used the
    limited-power sentence, a power judgment nothing had measured); the
    fallback reason is recorded in `schema["pre_trends"]["power_reason"]`
    (plain-English explanation; `power_status` carries the enum). A
    benchmark that cannot be recomputed is reported in `tier_reason` (code
    `not_recomputable`), and the summaries say the 80% benchmark could not
    be recomputed. When the benchmark is computed but the effect estimate
    is zero or not finite, the tier is `unknown` and the summaries give the
    80%-power MDV and say power relative to the effect is not defined.

  **The tier is computed on an 80%-power benchmark.** The phrasing above
  promises "80% power", so the MDV the tier uses is the MDV at target power
  0.80 for the result's own pretest form, `alpha`, violation weights and
  covariance. The default path fits at 0.80. A precomputed result at
  another target power is recomputed at 0.80 (a result at 0.80 is its own
  benchmark); before 2026-12 it was tiered on its own MDV, so a result at
  target 0.05, whose MDV is 0, read `well_powered`. The tier is `unknown`
  (never `well_powered`: a zero benchmark gets its own sentence, a
  non-finite one the limited-power sentence, an unrecomputable one the
  "power was not assessed" sentence) when the
  benchmark is 0 (the pretest rejects at least 80% of the time with no
  violation, for example the NIS test on 20 nearly independent pre-periods
  at `alpha = 0.10`; `mdv_share_of_att` is then None and the summaries say
  the benchmark test, its pre-period count and `alpha` cannot be summarized
  by an MDV), not finite (no violation along the tested direction reaches
  80%), or not recomputable (a result without weights or covariance). Every
  `ran` section carries `tier_target_power` (0.80), `tier_mdv`,
  `tier_max_abs_pre_violation`, `tier_pretest_form`, `tier_alpha`,
  `tier_n_pre_periods` (the benchmark test's coefficient count),
  `tier_reason_code` (None, `"zero_benchmark"`, `"benchmark_not_finite"`,
  `"not_recomputable"` or `"varying_base"`; renderers branch on it) and `tier_reason`
  (plain-English, None unless the tier is `unknown` for one of those
  reasons); `mdv`, `max_abs_pre_violation`, `target_power` and the power
  fields still describe the requested result. The power tier gets its own
  sentence, after the verdict sentence, naming the benchmark's test and
  reference distribution, pre-period count, `alpha` and violation shape
  ("Pre-trends power is measured on the NIS box test (normal cutoffs) on 5
  pre-periods at alpha 0.05 against a linear violation: that test is
  well-powered ..."; a Wald benchmark is the "joint Wald test (chi-square
  reference)"), and any detection claim is limited to that test. A
  survey-design verdict names its own reference ("joint p = 0.42, F
  reference with 8 denominator df", in both summaries and BusinessReport's
  full-report verdict line): with two leads, alpha 0.05 and 8
  denominator df the rejection cutoff on the Wald-statistic scale is 8.92,
  against 5.99 for the chi-square benchmark. On a varying-base CallawaySantAnna /
  DMLDiD fit (or a container from one; `tier_varying_base` true) the
  pre-period coefficients are consecutive-period comparisons, so every
  violation shape is a shift in those comparisons, not a level violation
  comparable with the effect: a linear outcome trend shifts each comparison
  by the slope times its observed gap, and a level gap that closes at the
  reference moves only the last comparison. The tier is therefore
  `unknown` (`tier_reason_code="varying_base"`, no `mdv_share_of_att`) for
  every shape; the summaries say power is not tiered (and, at an
  80%-power MDV of 0, that the benchmark test rejects at least 80% of the
  time with no violation) and point to `base_period='universal'` where the
  design supports it and every cohort shares one reference event time.
  BusinessReport's full report labels the MDV as a magnitude along the
  violation pattern and its largest pre-period value as a shift in
  consecutive-period comparisons. Restoring a tier needs
  a methodology derivation (tracked in `DEFERRED.md`). The default path's
  benchmark is the NIS test, while the displayed pre-trends p-value is
  typically the joint Wald test, and a precomputed result can use another
  `alpha` or set of pre-periods. BusinessReport lifts
  `target_power` and every `tier_*` key into `schema["pre_trends"]`, and
  when the target is not 0.80 `full_report()` labels the requested MDV
  with its target and also prints the 80%-power benchmark MDV and its max
  pre-period level deviation, which determine the tier (on a varying-base
  fit, where no tier is given, they are labelled as a magnitude along the
  violation pattern and the largest absolute shift in consecutive-period
  comparisons).

  Rationale: always-hedging phrasing under-sells well-designed
  studies; always-confident phrasing over-sells underpowered ones.
  The library already ships `compute_pretrends_power()`, so using it
  is the honest default rather than hedging every non-violation.

- **Note:** Pre-period covariance routing for staggered-estimator power.
  As of the PR-B PreTrendsPower implementation audit (Roth 2022),
  `compute_pretrends_power()` consumes the full `event_study_vcov`
  sub-block when it is available — CS fits (`staggered_results.py`
  populates the matrix; on bootstrap fits it is the covariance of the
  event-study bootstrap draws), non-bootstrap SA
  fits (the covariance of the averages, with the variance of the estimated cohort
  shares unless `cohort_shares="fixed"`), and
  admitted CS-/DMLDiD-/Stacked-sourced `aggregate('event_study')` containers
  carrying `vcov` (row M-024; StackedDiD persists its ES VCV in every
  inference mode, so Stacked containers always take this tier). The
  `PreTrendsPowerResults.covariance_source` field records the actual
  extraction path (`"full_pre_period_vcov"` vs `"diag_fallback"`), and
  the `DiagnosticReport.pretrends_power` block surfaces that label
  unchanged. There are two paths through the report layer with
  different downgrade semantics:

  - **New fits** (post-PR-B, `PreTrendsPowerResults.covariance_source`
    is populated): `DiagnosticReport` reads the persisted label
    directly. CS and non-bootstrap SA fits report
    `"full_pre_period_vcov"` and are NOT downgraded; paths without a
    stored covariance (replicate-weight CS / SA, bootstrap SA, bootstrap
    CS with `n_bootstrap` at or below the number of event times) report
    `"diag_fallback"` and also pass
    through unchanged (no "available but unused" concern — the
    estimator did its best with what was available).
  - **Legacy serialized results** (pre-PR-B, no
    `covariance_source` field on the object): the report layer falls
    back to type-based inference in
    `_infer_cov_source(source_fit)`. For event-study result types
    (CS / SA / etc.) with populated `event_study_vcov`, the legacy-
    ambiguous case still emits the conservative
    `"diag_fallback_available_full_vcov_unused"` sentinel and the
    `well_powered → moderately_powered` downgrade still applies —
    because without the persisted provenance we cannot rule out that
    the stored power was computed from `diag(ses^2)` under PR-A
    semantics. The removed `MultiPeriodDiDResults` without
    `interaction_indices` reported `"diag_fallback"` through 3.x (a
    genuine fallback, not the "available but unused" case, so no
    downgrade applied); that route went at 4.0.

  Remaining `"diag_fallback"` cases on new fits — replicate-weight CS,
  bootstrap CS with `n_bootstrap` at or below the number of event
  times, bootstrap / replicate-weight SA, bootstrap / replicate-weight
  TwoStageDiD, plus ImputationDiD / EfficientDiD — pass through unchanged because
  nothing better is available on those result types in those modes.
  StackedDiD and TwoStageDiD now persist `event_study_vcov` (4.0
  program row M-092): StackedDiD in EVERY inference mode (its
  reported event-study SEs are always the persisted matrix's
  diagonal), TwoStageDiD on the analytical paths only (bootstrap and
  replicate-weight modes clear it). Where the covariance is present,
  the PT check takes the joint-Wald path (subject to the hc2_bm
  policy and rank guard below); on the derived route the same
  covariance arrives via the container's `vcov` / `vcov_index`
  fields. Pretrends POWER: natively
  `compute_pretrends_power()` supports CS / SunAbraham fits and the TWFE
  event-study calendar container (the removed MPD's successor);
  since row M-024 a Stacked `results.aggregate('event_study')`
  CONTAINER also admits (kappa_pre >= 2). On CS fits (whose raw
  `event_study_effects` is None on every fit since 4.0),
  `DiagnosticReport` internally derives the CS
  container and feeds it to `compute_pretrends_power` /
  `HonestDiD.sensitivity_analysis` — CS is M-093-admitted with pinned
  raw-route parity; the admission set itself is unchanged (widening
  is a per-estimator methodology decision, ledger row M-093).
  Stacked/TwoStage NATIVE
  results remain outside DR's power applicability - within
  DiagnosticReport their covariance is consumed by the PT check and
  by the PRECOMPUTED-power provenance classifier only (a stored power
  result on a fit that now exposes a full VCV is labelled
  `"diag_fallback_available_full_vcov_unused"`).

- **Note:** hc2_bm parallel-trends policy (deviation by omission,
  documented). When the source fit's `vcov_type` is `"hc2_bm"`, the
  PT check does NOT run the covariance-based joint Wald even when a
  full event-study covariance is persisted: the generic chi-square /
  F(k, df_survey) reference ignores the CR2 / Bell-McCaffrey
  small-sample correction the estimator's own per-row inference
  applies, and the proper multi-constraint CR2 test (AHT/HTZ,
  `clubSandwich::Wald_test(test="HTZ")`) is not implemented (tracked
  in DEFERRED.md). The check instead runs Bonferroni over the
  BM-adjusted per-row p-values, preserving the small-sample
  correction. Additionally, the joint-Wald path fail-closes on
  provenance: if ANY retained pre-period row carries a non-finite
  p-value (hc2_bm BM-DOF failure, collapsed replicate-survey df), the
  check returns `method="inconclusive"` rather than computing a Wald
  statistic through effects whose inference the estimator refused to
  produce — the covariance-backed twin of the round-33/42 Bonferroni
  guards. Finally, the joint-Wald solve is rank-guarded: a
  cluster-sandwich covariance has rank bounded by the cluster-score
  dimension, so when the number of tested leads approaches the number
  of clusters the pre-period block is singular and `β′V⁻¹β` is a
  garbage (possibly negative) quadratic form. The check requires a
  finite, numerically full-rank, PSD block and a non-negative finite
  statistic; otherwise it falls back to Bonferroni over the per-row
  p-values (a documented conservative downgrade, not a defect).

- **Note:** Small-sample pre-trend policy (a library choice). The
  event-study PT check does NOT run the joint Wald when fewer than 10
  independent units per tested pre-period stand behind one of the
  pre-period coefficients; it runs Bonferroni over the per-row p-values
  instead (`method="bonferroni"`). The count is the smallest, over the
  tested event times, of the treated units behind the coefficient, or of
  the comparison units when they are fewer (clusters on a clustered fit,
  PSUs on a survey fit with a `psu`; of the PSUs, those that the variance
  uses, see "On a survey fit" in the next Note). Each estimator counts where it
  builds its event study, so the count has the sample of the estimate.
  A cohort's cell brings its treated units and the units it is compared
  with: for `CallawaySantAnna` and `DMLDiD` the members of the group-time
  contrast (the smaller of the two samples on a repeated cross-section),
  for `TripleDifference` its four groups, for `StackedDiD` the weighted
  rows of a sub-experiment, and for `SunAbraham` and `TwoStageDiD` the
  units of other cohorts with an untreated row in the cell's calendar
  period and in another one (never-treated units for `SunAbraham`). An
  event time counts each group over its cells, and no more than the sum
  of the cells' smallest groups. `StackedDiD` counts original units under
  either clustering, `cluster="unit_subexp"` included: a unit that serves
  in several sub-experiments is one independent unit. A bootstrapped
  `SunAbraham(cluster=...)` fit counts the named clusters, which its
  bootstrap resamples; a survey design with its own `psu=` counts those PSUs.
  **Limit:** this is a
  count of observed units, not of regression weights. On a `SunAbraham` or
  `TwoStageDiD` fit where many units, treated or comparison, are observed
  in only a few scattered periods, some of them can carry little or no
  weight in a coefficient and
  still count; the count is then too high, and the check can keep the
  joint Wald (and omit the caution) with fewer effective units than the
  rule asks for. Reason: the
  Wald statistic uses the inverse of an estimated covariance, which is
  poorly estimated with few units per pre-period, so it rejects far too
  often, and an F reference with the cluster degrees of freedom removes
  only part of the excess. Measured with no violation at a nominal 5%
  (`benchmarks/data/pretrend_small_sample.json`, 2,000 replications per
  cell; `CallawaySantAnna`, `SunAbraham`, `StackedDiD`, `TwoStageDiD`,
  `DMLDiD` and `TripleDifference`; unit, clustered, survey, few-control
  and staggered designs, 2 to 6 pre-periods):

  | Units per pre-period | Wald, chi-square | Wald, F | Bonferroni |
  |---|---|---|---|
  | below 2 | 17% to 46% | 15% to 36% | 7% to 22% |
  | 2 to 4 | 9% to 23% | 8% to 18% | 5% to 11% |
  | 4 to 7 | 7% to 12% | 6% to 10% | 4% to 8% |
  | 10 or more | 6% to 9% | 5% to 8% | 4% to 7% |

  Bonferroni has less power: against a linear pre-trend it detected 23%
  where the Wald detected 29% at 3 units per pre-period (whose rate
  without a trend was 16%), and 18% against 19% at 10. The policy also
  replaces the survey F reference below the threshold. The section then
  carries `n_smallest_group` and `smallest_group_kind` (`"units"` or
  `"clusters"`), and the verdict names the reason ("joint p = 0.29,
  Bonferroni over the pre-periods because the smallest group has 30
  units"). The `pretrends_power` section is
  unchanged: it names the test its benchmark uses, which is not the
  Bonferroni check, and covers the pre-periods that benchmark covers.

- **Note:** Few units behind a pre-period (a library choice). Within the
  event-study PT check, an event time is treated by its count of
  independent units or clusters, which the policy above defines
  (`ImputationDiD` counts like `TwoStageDiD`, `WooldridgeDiD` like
  `SunAbraham`). Two rules of `WooldridgeDiD`: with `method="logit"` or
  `"poisson"`, which have cohort effects and no unit effects, a unit observed
  once counts too; and under `control_group="not_yet_treated"` the placebos of
  the anticipation window are compared with every row that has no effect of its
  own. A `SunAbraham` fit with frequency weights and no named PSU or cluster
  counts every copy of a unit, as its variance and its bootstrap do:

  | Units or clusters | Treatment |
  |---|---|
  | 1 | left out of the check and named (`periods_left_out`) |
  | 2 to 11 | the larger of the reported p-value and the two-sided one of `t(count - 1)` for estimate / standard error, in a Bonferroni check, also when one event time is tested (`few_unit_periods`; per row `p_value_few_units`, `df_few_units`) |
  | 12 or more | unchanged |

  The data do not show how one unit varies, so neither does a standard
  error. An event time without a standard error is left out when the fit
  withheld it because one side rests on a single unit or cluster
  (`REGISTRY.md`, Note on estimates that rest on one cluster); that
  includes averages of cohorts of one unit each. This is reason enough:
  such an event time is left out also when it has a second defect, such as
  a negative Conley variance, because without that defect it would be left
  out as well. (One case is missed: on repeated cross-sections, a
  `CallawaySantAnna` cell with one treated PSU in a wave and a covariate
  with leverage 1 keeps the check `inconclusive`.)

  On a survey fit only the PSUs that the variance uses count. Those that the
  design fixes (a fully enumerated stratum, or a certainty PSU) have no
  sampling variance. Beside sampled PSUs they do not count, and a side of
  fixed PSUs only sets no count: the other side decides. One treated PSU that
  is all of its stratum, against 60 sampled comparison PSUs, has the count 60.
  If both sides are fixed, all PSUs count, but there is no standard error.

  PSUs that `lonely_psu="remove"` leaves out of the variance, because they are
  alone in their strata, do not count either, and a side can have only such
  PSUs. "One" means exactly one PSU that the variance uses. With none, or if
  the estimate also needs PSUs that are left out, or if the PSUs could not be
  counted, a missing standard error keeps the check `inconclusive`. For a side
  with none the report says so (`withheld_reason`), also when only one of
  several cohorts has such a side and the event time has fewer than two PSUs
  in all.

  Limit: if the other cohorts bring two or more PSUs, the event time has a
  standard error and is tested. That standard error leaves out the cohort
  without PSUs, as `lonely_psu="remove"` does everywhere, so it is too small
  if that cohort has much of the weight; the fit warns about the cells. With
  one such treated PSU beside 40 sampled ones the verdicts are those of a
  design without lonely PSUs. With 20 beside 20, 16% of 300 panels without a
  violation gave `clear_violation` instead of 7%, as without this rule.

  A standard error that is missing for another reason (the
  estimate is not identified, a census of both sides leaves no sampling
  variance, a covariate takes up the variation) keeps the whole check
  `inconclusive`. If no event time is left the check is `inconclusive`, never
  a pass. The t reference covers the small
  count, not every defect of the standard error: with 2 or 3 units that
  is itself too small on average, which the wide t(1) and t(2) tails
  make up for in the simulations below.

  Other variances. `hc2_bm` fits without a bootstrap keep their p-values, whose degrees of
  freedom already reflect the few units (rates without a violation:
  1.8% to 4.8%); they lose only the event times of one unit. `jackknife`
  fits follow the rule: their own reference, `t(H - 1)`, counts all
  clusters and not those of the smaller side (4% to 23% without the rule,
  1% to 6% with it).

  **Limit:** `TripleDifference` is not adjusted, neither by the t
  reference nor by leaving out event times. With several adoption cohorts
  it combines comparison cohorts by weights from estimated variances. A
  comparison cohort with one to three units in a group gets a variance
  that is too small and so a large weight, and the standard errors of all
  event times are then too small, also of those with 20 units and of the
  effects after treatment. The rule would not repair that
  (with such cohorts 80% to 86% false violations as it is, still 18% to
  38% with it). The report says that few units stand behind the pre-periods
  and that the check can find a violation when there is none.

  Fits without counts are checked as before and say so
  (`unit_counts_recorded: false`, and a section warning):
  `ChaisemartinDHaultfoeuille`, `SpilloverDiD`, `MultiPeriodDiD`, event
  studies saved by an older release, and `ImputationDiD` with
  `aggregate("event_study", balance_e=...)`.

  Why: the Bonferroni check alone finds a violation far too often when a
  few units stand behind a pre-period, and one such pre-period decides
  the verdict. Share of `clear_violation` verdicts without a violation,
  nominal 5% (`benchmarks/data/pretrend_few_units.json`: 180 cells of 500
  panels, 200 with a bootstrap; seven estimators without
  `TripleDifference`; independent, autocorrelated and unequal noise; unit,
  clustered, survey, bootstrap and jackknife fits and panels with missing
  rows; the first column already leaves out event times of one unit):

  | Treated units per cohort | Bonferroni, reported p-values | This rule |
  |---|---|---|
  | 1, 13, 4, 2, 1 (as in Castle Doctrine) | 3% to 36% | 2% to 13% |
  | 13, 4, 2, 2 | 5% to 44% | 2% to 10% |
  | 40, 40, 3 | 4% to 42% | 2% to 6% |
  | 3, 3, 3 | 9% to 24% | 1% to 5% |
  | 5 (one cohort) | 8% to 26% | 0% to 4% |
  | 8 (one cohort) | 6% to 24% | 1% to 5% |
  | 20, 26, with 4 never-treated units | 8% to 20% | 0% to 1% |
  | 20, 15 | 4% to 8% | 4% to 8% |
  | mean of all cells | 16.6% | 3.5% |

  The 13% is a cell of 200 panels (bootstrapped `TwoStageDiD`); 1,000
  other panels of that design gave 8.8%. The rule costs power where the
  violation shows at thin event times: a linear pre-trend of 0.2 per
  period (the unit noise has a standard deviation of 1) in all cohorts was
  found in 57% to 90% of panels with the first three designs, but in only
  5% to 6% with one cohort of 5 units and 11% to 13% with one of 8. A
  trend of 0.5 in the cohorts of 3 or fewer units alone was found in 30%
  to 49%.

  The limit of 12 was not part of the first design of the rule. It was
  added after the first simulation results, which had compared leaving
  out every event time with fewer than 5, 8 or 10 units and a t reference
  at every count, and was then checked on new layouts and seeds (117
  cells without a violation): mean 4.8% and largest 13.5%, against 17.3% and 65% for the Bonferroni check
  alone. The one cell above 10%, 13.5%, was a `CallawaySantAnna` fit with
  a varying base and 12 to 14 treated units whose noise had twice the
  variance of the others: at 12 units or more the rule changes nothing.

  With 2 to 11 units the check can hardly detect a violation at those
  event times, and a left-out event time is not checked at all. The
  section's `warnings` say both, so that `no_detected_violation` is not
  read as evidence of parallel trends there. For the same reason the
  summaries then say "do not reject parallel trends", also where the power
  benchmark is `well_powered`. `BusinessReport` shows them
  in its summary and full report (caveat topics
  `pretrends_periods_left_out` and `pretrends_small_sample`, severity
  `warning`), also for a section replayed through `precomputed=`.

- **Note:** Planned pre-trends power is refused. A
  `PreTrendsPowerResults` computed from a placebo event study of
  `diagnose_design` (`covariance_source == "placebo_draws"`) describes
  a design that had not been run, not the fit being reported, so
  `DiagnosticReport` and `BusinessReport` raise `ValueError` when it is
  passed as `precomputed["pretrends_power"]` (on every `BusinessReport`
  path, including `diagnostics=` and `auto_diagnostics=False`).
- **Note:** Cluster-jackknife parallel-trends policy (same deviation
  by omission as `hc2_bm`). When the source fit's `vcov_type` is
  `"jackknife"` (`CallawaySantAnna`), the PT check does NOT run the
  covariance-based joint Wald: no reference distribution is
  established for a Wald statistic built on a delete-one-cluster
  covariance, the chi-square reference ignores the `t(H - 1)` reference
  the per-row jackknife inference uses, and that covariance is singular
  or near-singular when the number of pre-periods approaches the number
  of clusters. The check runs Bonferroni over the per-row `t(H - 1)`
  p-values (`method="bonferroni"`), and the Note "Few units behind a
  pre-period" applies to it. Measured size without that Note and with no
  violation, nominal 5% (`benchmarks/data/cs_jackknife_size.json`; `J` =
  treated clusters per cohort): 8-29% at `J = 2`, 6-14% at `J = 3`,
  5-12% at `J = 4`, 4-7% from `J = 6`. It flags a violation too often
  when the earliest pre-periods rest on very few treated clusters; the
  chi-square joint Wald on the same covariance rejected 49-71% at
  `J = 2`. The `pretrends_power` section is skipped for a jackknife fit
  (`status="skipped"` with the reason): the power calculation models a
  normal-reference Wald pre-test on the event-study covariance, which
  is not the test applied to the fit, so its MDV would overstate what
  that test can detect. `compute_pretrends_power` called directly on
  the container from `results.aggregate("event_study")` is not guarded:
  the container records no variance-estimator provenance (tracked in
  `TODO.md`).

- **Note:** Unit-translation policy. BusinessReport does not
  arithmetically translate log-points to percents or level effects to
  log-points. The estimate is rendered in the scale the estimator
  produced; `outcome_unit="log_points"` emits an informational
  caveat. The policy avoids guessing the underlying model (no
  estimator in the library currently exports both log and level
  coefficients), which would be unsafe in the presence of non-linear
  link functions (Poisson QMLE, logit).

- **Note:** Single-knob `alpha` with preserved-native-CI fallback.
  BusinessReport exposes only `alpha` (defaults to `results.alpha`);
  there is no separate `significance_threshold` parameter. When the
  requested `alpha` matches the fit's native level, it drives both the
  CI level (`(1 - alpha) * 100`% interval) and the phrasing tier
  threshold ("statistically significant at the (1 - alpha) * 100%
  level"). When the requested `alpha` differs from the fit's native
  level (e.g., the user asks for `alpha=0.10` on a result fit with
  `alpha=0.05`), BusinessReport does NOT recompute the CI at the
  requested level, because the stored CI is the only quantile the
  underlying estimator supplied (bootstrap distributions and
  finite-df analytical variances are not always retained on the
  result). Instead, the schema preserves the fit's native CI (with its
  original level) and uses the requested `alpha` only for the
  significance-phrasing threshold, and emits an
  `alpha_override_preserved` caveat describing the mismatch. This is
  the conservative choice: it avoids silently recomputing CIs under
  assumptions the estimator may not support.

- **Note:** Schema stability policy for the AI-legible `to_dict()`
  surface. New top-level keys count as additive (no version bump); new
  values in any `status` enum count as breaking (agents doing
  exhaustive pattern match will break on unknown enums); renames and
  removals count as breaking. The `BUSINESS_REPORT_SCHEMA_VERSION`
  and `DIAGNOSTIC_REPORT_SCHEMA_VERSION` constants bump independently.
  The v3.2 CHANGELOG marks both schemas experimental so users do not
  anchor tooling on them prematurely; a formal deprecation policy will
  land within two subsequent PRs.

- **Note:** `DIAGNOSTIC_REPORT_SCHEMA_VERSION` 3.0 -> 4.0 and `BUSINESS_REPORT_SCHEMA_VERSION`
  4.0 -> 5.0 (2026-12, #1393): the sensitivity block's `conclusion` has the new value
  `"not_assessed"` when the robust interval is undefined at every M of the grid. It was
  `"fragile"` there. The change of vocabulary in an existing string field is breaking under
  the policy above. `breakdown_M` keeps the value of the
  breakdown search, which also looks at M = 0 and may find an interval there; it is 0 when that
  one is undefined too, as with no residual degrees of freedom.

- **Note:** No schema-version bump for the pre-trends power tier on the
  80%-power benchmark (2026-12). The `tier_*` keys are new nested keys
  (additive), and `tier` keeps its vocabulary (`unknown` was already a
  value). A given result can move between existing tier values because a
  mis-tier is fixed, as with any methodology fix; that differs from the
  "value changes in an existing string field are renames" precedent below,
  which covers a change in the vocabulary a field emits. `mdv_share_of_att`
  keeps its type (float or None) and, on every default-path section, its
  meaning; its value changes for a precomputed result at a target other
  than 0.80 (now the benchmark ratio, so it is no longer
  `max_abs_pre_violation / |att|` there; `tier_max_abs_pre_violation` is the
  matching numerator) and for a zero benchmark (now None).

- **Note:** `BUSINESS_REPORT_SCHEMA_VERSION` 2.0 -> 3.0 at the 4.0 cut
  (PR 2, 2026-10-18): the StackedDiD `assumption` block drops the legacy
  `clean_control` key that mirrored `control_group` through the 3.9 shim
  window (ledger row M-095; spec section 5 forbids deprecated names in
  serialized output from 4.0). A key removal is breaking under the policy
  above, hence the major bump; `DIAGNOSTIC_REPORT_SCHEMA_VERSION` stays 2.0.

- **Note:** `DIAGNOSTIC_REPORT_SCHEMA_VERSION` 2.0 -> 3.0 and
  `BUSINESS_REPORT_SCHEMA_VERSION` 3.0 -> 4.0 at the 4.0 cut (PR 5b,
  2026-10-26, the M-050..M-058 storage flip): the nine flipped containers
  store the canonical quintet natively, so `_extract_scalar_headline`'s
  legacy `overall_*` / `overall_att_*` alias row was deleted and
  `_reporting_helpers.describe_target_parameter` reports the raw attribute
  the scalar comes from as `att`. Observable in the schemas: DR's
  `headline_metric.name` and both reports' `target_parameter.headline_attribute`
  read `"att"` where they read `"overall_att"` under 3.x (BR's `headline`
  block carries no name key, so BR's bump covers `headline_attribute` only).
  Value changes in an existing string field are renames under the policy
  above, hence the major bumps. Item 6 (2026-10-27, the DDD container
  unification, row M-014) folds into the SAME bump - DR 3.0 / BR 4.0 had not
  shipped: `StaggeredTripleDiffResults` is retired, so the DR class-name
  string and BR's `class_name` read `TripleDifferenceResults` for staggered DDD
  fits, their `target_parameter.headline_attribute` reads `"att"` (the last
  `"overall_att"`), and both schemas gain an additive `design` key - top-level
  in DR, inside BR's class-name block - holding `"2x2x2"` / `"staggered"` for
  `TripleDifferenceResults` and `None` for every other estimator (additive
  keys need no bump under the policy above). No further version change.

- **Note:** Schema version 2.0 (both BR and DR). The BR/DR gap #6
  target-parameter PR adds the `headline.status` /
  `headline_metric.status` value `"no_scalar_by_design"` (used for
  the dCDH `trends_linear=True, L_max>=2` configuration where
  `overall_att` is intentionally NaN). Per the stability policy
  above, new enum values are breaking changes, so
  `BUSINESS_REPORT_SCHEMA_VERSION` and
  `DIAGNOSTIC_REPORT_SCHEMA_VERSION` bumped from `"1.0"` to
  `"2.0"`. The schemas remain marked experimental, so the formal
  deprecation policy does not yet apply.

- **Note:** `headline.ci_level` carries the EXACT confidence level in
  percent: an `int` for integral coverage (`95` at `alpha=0.05`, byte-
  identical to the historical value) and a `float` for fractional coverage
  (`97.5` at `alpha=0.025`, previously rounded to `98`). No version bump:
  the key, its meaning, and every integral value are unchanged; only
  previously misreported fractional levels change, and they change type
  rather than enum membership. Every text surface (summary headers,
  event-study table headers, sup-t band labels, report prose) derives its
  percent from the same `results_base._coverage_level` / `_coverage_pct`
  helpers, so display and schema cannot disagree.

## Reference implementation(s)

The phrasing rules follow the guidance in:

- Baker, A. C., Callaway, B., Cunningham, S., Goodman-Bacon, A., &
  Sant'Anna, P. H. C. (2025). *Difference-in-Differences Designs: A
  Practitioner's Guide.* (The 8-step workflow enforced through
  `diff_diff/practitioner.py`.)
- Rambachan, A., & Roth, J. (2023). *A More Credible Approach to
  Parallel Trends.* Review of Economic Studies. (HonestDiD sensitivity;
  the pre-test power caveat directly shaped the three-tier power
  phrasing.)
- Roth, J. (2022). *Pretest with Caution: Event-study Estimates after
  Testing for Parallel Trends.* American Economic Review: Insights.
  (Motivates the power-aware phrasing tiers.)

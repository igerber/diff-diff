BusinessReport
==============

``BusinessReport`` wraps a fitted diff-diff estimator result object (every
scalar estimator result except the three rejected by type: ``EventStudyResults``
surfaces, ``DurationDiDResults`` and ``ForecastedTreatmentEffectsResults`` — use
``results.summary()`` and ``results.aggregate("event_study")`` there, and
``results.pretest`` for ``DurationDiDResults``) and produces
stakeholder-ready output:

- ``summary()`` — a short paragraph block suitable for an email or Slack.
- ``full_report()`` — a structured multi-section markdown report.
- ``to_dict()`` — a stable AI-legible structured schema (single source
  of truth; prose renders from this dict).

By default, BusinessReport constructs an internal ``DiagnosticReport``
to surface pre-trends, sensitivity, and other validity checks as part
of the narrative. Pass ``auto_diagnostics=False`` to skip this, or
``diagnostics=<DiagnosticReport>`` to supply an explicit one.

Pre-computed diagnostics can be forwarded directly to the auto-
constructed ``DiagnosticReport`` via
``precomputed={'parallel_trends': ...}``,
``precomputed={'sensitivity': ...}``,
``precomputed={'pretrends_power': ...}``, or
``precomputed={'bacon': ...}`` — same keys as
``DiagnosticReport(precomputed=...)``. DR validates keys and rejects
estimator-incompatible entries.

Data-dependent checks (2x2 parallel trends on simple DiD,
Goodman-Bacon decomposition on staggered estimators, the EfficientDiD
Hausman PT-All vs PT-Post pretest) require the raw panel + column
names. Pass ``data``, ``outcome``, ``treatment``, ``unit``, ``time``,
and/or ``first_treat`` to ``BusinessReport`` and they are forwarded
to the auto-constructed ``DiagnosticReport``. Without these kwargs,
those specific checks are skipped with an explicit reason while the
rest of the report still renders.

With ``unit``, the 2x2 parallel-trends check compares the trends of the two
groups with unit and period effects and clusters by unit, or by the cluster column of
the fit if it has another one (``cluster="state"``). The data must then hold that column,
constant within units; otherwise the check is ``inconclusive``. So is the check of a panel
fit with a Conley variance, which it does not have. Without ``unit``, or when the
rows are repeated cross-sections, it tests the gap between the group means over
time; the report then carries a warning with the assumption this needs.

A ``DiDResults`` does not store when treatment began. The 2x2 parallel-trends check
therefore needs the periods before treatment: pass ``pre_periods``, or ``first_treat``
(the column with each unit's first treated period; 0, infinite or missing for
never-treated units), and the periods before the earliest first treatment of any unit are
used. If a row of the treated group has no first treatment, there is no verdict.
Without either, the check gives no verdict: it is ``inconclusive`` with the reason.
``pre_periods`` wins if both are given; the report warns if it holds periods from the
first treatment on.

.. code-block:: python

   from diff_diff import BusinessReport, DifferenceInDifferences

   did_result = DifferenceInDifferences().fit(
       df, outcome="y", treatment="treated", post="post"
   )
   report = BusinessReport(
       did_result, data=df, outcome="y", treatment="treated", unit="unit",
       time="period", pre_periods=[0, 1, 2, 3],
   )

For survey-weighted fits (any result carrying
``survey_metadata``) pass the original ``SurveyDesign`` via
``survey_design=<design>``. It is threaded through to
``BaconDecomposition.fit`` for a fit-faithful Goodman-Bacon replay. When
``survey_metadata`` is set but ``survey_design`` is not supplied,
Bacon is skipped with an explicit reason so the report never emits
an unweighted decomposition for a design that differs from the
estimate. The simple 2x2 parallel-trends helper has no survey-aware
variant and is skipped unconditionally on a survey-backed
``DiDResults`` regardless of ``survey_design``; supply
``precomputed={'parallel_trends': ...}`` with a survey-aware
pretest to opt in.

Methodology deviations (no traffic-light gates, pre-trends verdict
thresholds, power-aware phrasing, unit-translation policy, schema
stability) are documented in :doc:`/methodology/REPORTING`.

``pre_trends`` names the event times that the pre-trend check leaves out because
one unit stands behind them (``periods_left_out``) and those it compares with a t
distribution because fewer than 12 do (``few_unit_periods``); the summary states
both as caveats.

The schema carries a top-level ``target_parameter`` block
(experimental) naming what the headline scalar represents per
estimator — simple ATT, event-study average, DID_M, DID_1,
cost-benefit delta, dose-response aggregate, factor-model-adjusted ATT,
etc. For the dCDH dynamic branch with ``trends_linear=True`` and
``L_max>=2``, the scalar is intentionally NaN and
``aggregation`` is ``"no_scalar_headline"`` with
``headline_attribute`` set to ``None``. Agents should dispatch on
this case and inspect the headline ``reason`` field, which
distinguishes the populated-surface subcase (per-horizon table
available on ``linear_trends_effects``) from the empty-surface
subcase (no horizons survived estimation; re-fit with a larger
``L_max`` or with ``trends_linear=False``). See the "Target
parameter" section of :doc:`/methodology/REPORTING`
for the full per-estimator dispatch table and schema shape.

The schema also carries a top-level ``design_reconciliation`` block, ``None``
unless ``design_reconciliation=`` is passed: the
:class:`~diff_diff.DesignReconciliationResults` returned by
:meth:`DesignLock.fit() <diff_diff.DesignLock.fit>` or by
:meth:`DesignLock.reconcile() <diff_diff.DesignLock.reconcile>` with
``results=``. It must have been made for the results being reported. The report
then states whether the analysis is ``match`` or ``deviates`` against the design
lock, names the deviating items and counts the checks that were not run.
``choices_status`` (estimator, settings, columns, alpha) and ``design_status``
(the data and the realized design) tell a changed analysis from a study whose
panel has another shape than the diagnosed one. The report does not
say when the design was fixed, which a lock does not record. See
:doc:`design` for the workflow and the "Design reconciliation" section of
:doc:`/methodology/REPORTING` for the block and its wording.

Example
-------

.. code-block:: python

   from diff_diff import CallawaySantAnna, BusinessReport, generate_staggered_data

   # Staggered-rollout loyalty program across stores
   df = generate_staggered_data(
       n_units=60, n_periods=10, cohort_periods=[4, 7],
       never_treated_frac=0.3, treatment_effect=5.0, seed=42,
   ).rename(columns={"unit": "store", "outcome": "revenue"})

   cs = CallawaySantAnna(base_period="universal").fit(
       df, outcome="revenue", unit="store", time="period",
       first_treat="first_treat",
   )
   # The auto-constructed DiagnosticReport derives the event-study
   # surface internally via post-fit aggregate('event_study') when the
   # pre-trends checks need it.
   report = BusinessReport(
       cs,
       outcome_label="Revenue per store",
       outcome_unit="$",
       business_question="Did the loyalty program lift revenue?",
       treatment_label="the loyalty program",
       # Optional: panel + column names so auto diagnostics can run the
       # data-dependent checks (2x2 PT, Goodman-Bacon, EfficientDiD
       # Hausman). Without these the auto path still runs and just
       # skips those checks.
       data=df,
       outcome="revenue",
       unit="store",
       time="period",
       first_treat="first_treat",
   )
   print(report.summary())

API
---

.. autoclass:: diff_diff.BusinessReport
   :no-index:
   :members:
   :show-inheritance:

.. autoclass:: diff_diff.BusinessContext
   :no-index:
   :members:
   :show-inheritance:

.. autodata:: diff_diff.BUSINESS_REPORT_SCHEMA_VERSION

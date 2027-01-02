DiagnosticReport
================

``DiagnosticReport`` orchestrates the library's existing diagnostic
functions (parallel trends, pre-trends power, HonestDiD sensitivity,
Goodman-Bacon, design-effect, EPV, heterogeneity, and estimator-native
checks for SyntheticDiD and TROP) into a single report with a stable
AI-legible schema. ``EventStudyResults`` surfaces, ``DurationDiDResults``
and ``ForecastedTreatmentEffectsResults`` are rejected by type (the battery is keyed to scalar mean-outcome
parallel-trends estimators; for DurationDiD use ``results.pretest`` and
``results.summary()``, and for ForecastedTreatmentEffects
``results.to_dataframe(level="placebo_dates")``).

Construction is free; accessing ``applicable_checks`` may derive the
fit's post-fit event-study surface once (a view or kit recompute via
``results.aggregate('event_study')``, cached for the report's
lifetime, and only when the raw ``event_study_effects`` field is
absent); ``run_all()`` triggers the full check computation and caches.
A second call to ``to_dict()`` or ``summary()`` reuses the cached
result.

Methodology deviations (no traffic-light gates, opt-in placebo
battery, estimator-native diagnostic routing, power-aware phrasing
threshold) are documented in :doc:`/methodology/REPORTING`.

The schema carries a top-level ``target_parameter`` block
(experimental) naming what the headline scalar represents per
estimator. See the "Target parameter" section of
:doc:`/methodology/REPORTING`
for the per-estimator dispatch and schema shape.

Data-dependent checks (2x2 parallel trends on simple DiD,
Goodman-Bacon decomposition on staggered estimators, the EfficientDiD
Hausman PT-All vs PT-Post pretest) require the raw panel + column
names. Pass ``data``, ``outcome``, ``treatment``, ``unit``, ``time``,
and/or ``first_treat`` and they feed the runners. Without these
kwargs, those specific checks are skipped with an explicit reason
while the rest of the battery still runs.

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

   from diff_diff import DiagnosticReport, DifferenceInDifferences

   did_result = DifferenceInDifferences().fit(
       df, outcome="y", treatment="treated", post="post"
   )
   report = DiagnosticReport(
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
estimate; alternatively supply
``precomputed={'bacon': <BaconDecompositionResults>}`` with a
survey-aware result.

The simple 2x2 parallel-trends helper has no survey-aware variant
and is skipped unconditionally on a survey-backed ``DiDResults``
regardless of ``survey_design`` — the helper cannot consume the
design even when it is available. Supply
``precomputed={'parallel_trends': <dict>}`` with a survey-aware
pretest result to opt in.

The event-study pre-trend check leaves out the event times that rest on a single
treated or comparison unit (or cluster) and names them (``periods_left_out``).
With 2 to 11 units it compares the estimate with a t distribution
(``few_unit_periods``), and the report says that it can hardly detect a violation
there. If no event time is left, the verdict is ``inconclusive``. See "Few units
behind a pre-period" in :doc:`/methodology/REPORTING`.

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

   from diff_diff import CallawaySantAnna, DiagnosticReport

   cs = CallawaySantAnna(base_period="universal").fit(
       df, outcome="outcome", unit="unit", time="period",
       first_treat="first_treat",
   )
   # The event-study-gated checks (parallel trends, pre-trends power,
   # sensitivity) derive the surface internally via the result's
   # post-fit aggregate('event_study') when needed.
   dr = DiagnosticReport(
       cs,
       data=df,
       outcome="outcome",
       unit="unit",
       time="period",
       first_treat="first_treat",
   )
   print(dr.summary())
   dr.to_dataframe()  # one row per check

API
---

.. autoclass:: diff_diff.DiagnosticReport
   :no-index:
   :members:
   :show-inheritance:

.. autoclass:: diff_diff.DiagnosticReportResults
   :no-index:
   :members:
   :show-inheritance:

.. autodata:: diff_diff.DIAGNOSTIC_REPORT_SCHEMA_VERSION

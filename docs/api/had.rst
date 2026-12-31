Heterogeneous Adoption Difference-in-Differences
================================================

Estimator for designs where **no unit remains untreated** at the post period.
Every unit `g` is exposed to treatment at the same single date but adoption
intensity (dose) varies across units; there is no genuinely untreated control
group to anchor a standard DiD contrast.

This module implements the methodology from de Chaisemartin, Ciccia,
D'Haultfœuille & Knau (2026), "Difference-in-Differences Estimators When No
Unit Remains Untreated" (arXiv:2405.04465v6), which:

1. **Targets WAS or WAS_{d̲} depending on design path:** Design 1' (the
   QUG / Quasi-Untreated-Group case with ``d̲ = 0``) identifies the
   Weighted Average Slope (WAS, paper Equation 2); Design 1 (no QUG,
   ``d̲ > 0``) identifies ``WAS_{d̲}`` under Assumption 6, or sign
   identification only under Assumption 5 (neither additional assumption
   is testable via pre-trends). The shipped result classes expose
   ``target_parameter == "WAS"`` versus ``"WAS_d_lower"`` so callers can
   key on the resolved estimand.
2. **Estimates the mean outcome change at the lowest dose, then the average
   slope above it.** The continuous paths (``continuous_at_zero`` for
   Design 1', ``continuous_near_d_lower`` for Design 1) get that baseline as
   the intercept of a local-linear regression at the boundary of the dose
   support. The ``mass_point`` path (Design 1) uses the units at the lowest
   dose; on request that can be the untreated units (see below). The estimate
   is the mean outcome change minus the baseline, divided by
   the mean of ``dose - d_lower`` over all units (survey-weighted when a design
   is given). ``d_lower`` is the lowest dose for Design 1 and 0 for Design 1'.
   The path is auto-detected from the dose distribution.
3. **Provides bias-corrected confidence intervals** ported from the
   ``nprobust`` machinery for the continuous-dose paths, and a
   structural-residual 2SLS sandwich for the mass-point path.
4. **Extends to multi-period event-study settings** (paper Appendix B.2),
   restricting staggered-timing panels to the last-treatment cohort (which
   retains never-treated units as comparisons) with pointwise per-horizon CIs.

.. note::

   **When to use HAD.** Use ``HeterogeneousAdoptionDiD`` when your panel has
   no untreated unit at the post period (e.g. universal-rollout policies,
   industry-wide tariff changes) but treatment intensity varies across
   units. For panels with a never-treated control group and continuous
   treatment, the estimator depends on the question:
   :class:`~diff_diff.ContinuousDiD` gives the effect at each dose, and
   ``design="mass_point"`` gives the average slope (WAS) against the untreated
   units, see the next note. For binary
   reversible treatments, use :class:`~diff_diff.ChaisemartinDHaultfoeuille`.

.. note::

   **Untreated units and a gap above 0.** The Design 1' fit needs doses close to
   0. If some units are untreated (dose 0) and the other doses start well above 0,
   or if doses are rounded to a few values, the fit can stop with a ``ValueError``
   that gives the number of units at dose 0, the next dose and the number of
   distinct doses near 0. A fit that runs warns in two cases: the gap from 0 to the
   lowest positive dose is wider than the span of the lowest 21 distinct positive
   doses, so the baseline depends on the fit across the gap; or a local polynomial fit has fewer
   distinct doses than coefficients, so rounding error can decide whether the fit
   runs and what bandwidth it gets. A smaller gap, or milder rounding, gives no
   warning.

   ``HeterogeneousAdoptionDiD(design="mass_point")`` uses the untreated units as
   the comparison group. The estimate is the mean outcome change minus that of
   the untreated units, divided by the mean dose, and ``target_parameter`` is
   ``"WAS"``. It needs parallel trends between the untreated units and all
   units, and neither Assumption 5 nor 6. This use of the mass-point design is
   an extension of the paper, and ``design="auto"`` never selects it.
   ``vcov_type`` defaults to ``"hc1"`` here, and to ``"classical"`` when the
   lowest dose is positive. The classical SE assumes homoskedastic
   structural residuals, which fails for example when the effect per dose unit
   varies; its 95% interval then covered 67% to 83% in
   simulation with 80% untreated. The ``"hc1"`` interval covered 85% to 91% with
   5 untreated units and 93% to 95% with 15 or more. If one side is a single
   unit or cluster, the estimate is kept and the inference is NaN.

.. note::

   **Event times are elapsed time.** In an event study, ``event_times`` are the
   differences between the period labels and the first treatment period: periods
   2010, 2012, 2014 and 2016 with treatment from 2014 give ``-4``, ``0`` and ``2`` (2012
   is the baseline). ``trends_lin=True`` measures each unit's trend per unit of time
   in the same way. Unevenly spaced periods give a warning (it looks at every period
   in the data, also those of cohorts that are dropped), and fractional labels
   are refused. If the labels are codes (such as 20241 for a quarter), number the
   periods first so that a missing period stays a gap, for example
   ``4 * year + quarter``, and recode ``first_treat`` the same way. The R package
   ``DIDHAD`` counts periods by position, so its ``trends_lin`` estimates differ when the
   spacing is uneven.

   Dates (``datetime64``, not pandas ``Period``) and ordered categoricals are accepted,
   and their positions are counted.
   ``trends_lin=True`` refuses them, here and in the pretests, because the time between
   two periods is not known: number the periods first.

.. note::

   **Interval on the continuous designs.** Its standard error covers the fitted
   baseline only, as in the paper's Equation 8, and leaves out the sampling
   variation of the mean outcome change and the mean dose. That is negligible in
   large samples without untreated units. With many untreated units and an effect
   per dose unit that varies, the interval is too narrow: with 2,000 units, 30%
   untreated and doses from 0, coverage was 39% to 84% in simulation. The Registry
   has the numbers.

.. note::

   **Inference contract.** Per-horizon CIs are always pointwise. There are
   two SE regimes selected by call site:

   - **Unweighted** - continuous paths use the CCT-2014 robust SE
     from the in-house ``lprobust`` port; the mass-point path uses a
     structural-residual 2SLS sandwich. No cross-horizon covariance.
   - ``survey_design=SurveyDesign(weights="col", ...)`` (the sole
     weighting entry; accepts strata / PSU / FPC) - both paths compose
     Binder (1983) Taylor-series linearization with ``df_survey`` threaded
     into ``safe_inference``. Yields ``variance_formula="survey_binder_tsl"``
     / ``"survey_binder_tsl_2sls"``. A bare ``cluster=`` (unweighted) gives
     the CR1 2SLS sandwich on the mass-point path; for weighted clustering
     use ``survey_design=SurveyDesign(weights='<weight_col>',
     psu='<cluster_col>')`` (which composes Binder-TSL through the PSU).
     ``hc2`` / ``hc2_bm`` raise ``NotImplementedError``: they need a
     2SLS-specific leverage derivation, which has not been worked out.

   ``survey_design=`` is the sole weighting entry on every HAD surface:
   ``HeterogeneousAdoptionDiD.fit`` and all 7 pretest helpers raise
   ``TypeError`` on the old ``weights=`` / ``survey=`` arguments. Array-in helpers
   (``stute_test``, ``yatchew_hr_test``, ``stute_joint_pretest``) take the
   pweight-only shortcut ``survey_design=make_pweight_design(weights)``;
   data-in surfaces use ``survey_design=SurveyDesign(weights="col_name",
   ...)`` against ``data``. ``qug_test`` is the exception: the QUG step has
   no survey-aware counterpart (see the *HeterogeneousAdoptionDiD* section of
   the :doc:`Methodology Registry </methodology/REGISTRY>`) and always
   raises ``NotImplementedError`` on ``survey_design=``. The composite workflow ``did_had_pretest_workflow``
   handles this by skipping QUG under survey dispatch and emitting a
   ``UserWarning``.

   A simultaneous confidence band (sup-t) is available on the event-study
   path via ``cband=True`` whenever ``survey_design=`` **or**
   ``cluster=`` is supplied. With a bare ``cluster=`` the band is
   cluster-robust (pointwise CIs are cluster-robust too) on an unweighted
   fit, on both designs; ``cluster=`` + ``survey_design=`` is rejected -
   for weighted clustering pass
   ``survey_design=SurveyDesign(weights='<weight_col>', psu='<cluster_col>')``
   (which takes the survey Binder-TSL branch, not the bare-cluster branch).
   Joint cross-horizon analytical covariance is not computed. With a few hundred
   units on the continuous designs, the band is too narrow: a 95% band covered
   all horizons in 80% to 86% of simulated panels with 250 units, and in 92% to
   93% with 1,000 units.

   **Mass-point** ``vcov_type="classical"`` **deviation.** The mass-point
   ``survey_design=SurveyDesign(...)`` paths (static and event-study)
   reject ``vcov_type="classical"`` with
   ``NotImplementedError`` **when** ``cluster=`` **is not set** (a ``cluster=``
   fit computes the CR1 sandwich regardless of ``vcov_type``, so no
   classical/HC1 mismatch arises). The per-unit 2SLS influence function returned
   by the mass-point fit is HC1-scaled so that
   ``compute_survey_if_variance`` and the sup-t bootstrap target
   ``V_HC1`` consistently; mixing it with a classical analytical SE
   would silently report a ``V_HC1``-targeted variance under a
   ``classical`` label. Use ``vcov_type="hc1"``
   explicitly (when the lowest dose is positive, the default is classical and
   triggers the guard; with untreated units as the mass point it is HC1).

   ``cluster=`` **+** ``survey_design=`` **deviation.** On both designs,
   ``cluster=`` + ``survey_design=SurveyDesign(...)`` (static and
   event-study) is rejected outright regardless of ``vcov_type``: the
   survey path composes Binder-TSL variance, which would silently
   override the cluster-robust sandwich. Workarounds: ``cluster=`` alone
   (unweighted cluster-robust), or route clustering through
   ``survey_design=SurveyDesign(weights='<weight_col>', psu='<cluster_col>')``. All other
   ``cluster=`` compositions are supported end-to-end, including the
   ``cluster=`` + event-study-mode + ``cband=True`` mass-point
   path: the clustered sup-t band draws cluster-level multipliers on the
   per-unit influence function and normalizes by the CR1 analytical SE
   (variance families reconciled via the ``√(G/(G-1))`` CR1 scalar).

.. note::

   **When the standard error can be wrong (continuous designs).** The
   continuous paths measure noise by comparing each unit with the units whose
   doses are closest (nearest-neighbour residuals, the default of the R package
   ``nprobust``). Two situations need care.

   *A steep dose effect and few units: intervals too wide.* Units with slightly
   different doses then differ mainly because of the effect, and that difference
   is counted as noise. The typical sign is a post-treatment standard error many
   times the placebo ones, although noisier post-treatment outcomes look the
   same. As a rough sensitivity check, subtract ``result.att * dose`` from the
   post-treatment outcome and refit. A large fall in the standard error suggests
   that the slope was inflating it. It is not proof, because the refit also
   selects new bandwidths, and a small fall does not rule the problem out. Do not
   report the refit's standard error as a corrected one.

   *Similar doses within clusters: name the cluster.* If units in the same region
   or PSU have similar doses, their closest neighbours are each other. Whatever
   the region shares cancels out, and the default standard error can be far too
   small. **Name the cluster whenever units share a source of the dose**, with
   ``cluster=`` or ``survey_design=SurveyDesign(..., psu=...)``: each unit is then
   compared with the three closest *other* clusters, one unit from each. The fit
   cannot detect the grouping by itself. This rule is specific to diff-diff, and
   ``nprobust`` has no counterpart. In simulation, 95% intervals then covered the
   true effect about 90% of the time when doses were similar within 50 clusters,
   not 95%, because only a dozen clusters lie near the lowest dose. With a steep
   dose effect these intervals can also be much too wide, for the reason given
   above. They can also be too wide when each cluster has one dose and cluster
   sizes are very unequal; the Registry section named below gives numbers. If all units within the bandwidth belong to one cluster, the standard
   error is NaN, with a warning.

   The *HeterogeneousAdoptionDiD* section of the
   :doc:`Methodology Registry </methodology/REGISTRY>` gives the simulations. The
   mass-point path does not use these residuals.

.. tip::

   For an end-to-end walkthrough with sampling weights, strata, PSUs and a finite
   population correction, including the pre-test workflow, see
   `Tutorial 22: Survey-Weighted HAD
   <../tutorials/22_had_survey_design.ipynb>`_.

HeterogeneousAdoptionDiD
------------------------

.. autoclass:: diff_diff.HeterogeneousAdoptionDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

HeterogeneousAdoptionDiDResults
-------------------------------

Single-period results container for ``HeterogeneousAdoptionDiD`` estimation.

.. autoclass:: diff_diff.HeterogeneousAdoptionDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

HeterogeneousAdoptionDiDEventStudyResults
-----------------------------------------

Multi-period event-study results container for the Appendix B.2 extension.

.. autoclass:: diff_diff.HeterogeneousAdoptionDiDEventStudyResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

HAD Pretests
------------

Diagnostic pretests for the HAD identification assumptions from de Chaisemartin
et al. (2026). The composite orchestrator
:func:`~diff_diff.did_had_pretest_workflow` is a diagnostic battery only - it
does NOT pick the HAD design path (``continuous_at_zero`` /
``continuous_near_d_lower`` / ``mass_point``); that is auto-detected inside
:meth:`HeterogeneousAdoptionDiD.fit` from the dose support. The workflow has
two modes selected from the panel shape: a two-period first-differenced
sample runs the single-period tests; a multi-period panel (three or more
periods) runs the joint multi-period tests. Both modes return a unified
:class:`~diff_diff.HADPretestReport`.

.. versionchanged:: 4.0
   The ``aggregate=`` override was removed; the mode always follows the
   panel shape.

.. autofunction:: diff_diff.did_had_pretest_workflow

.. autoclass:: diff_diff.HADPretestReport
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Single-period tests (two-period panels)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: diff_diff.qug_test

.. autofunction:: diff_diff.stute_test

.. autofunction:: diff_diff.yatchew_hr_test

.. autoclass:: diff_diff.QUGTestResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: diff_diff.StuteTestResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: diff_diff.YatchewTestResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Joint multi-period tests (multi-period panels)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: diff_diff.stute_joint_pretest

.. autofunction:: diff_diff.joint_pretrends_test

.. autofunction:: diff_diff.joint_homogeneity_test

.. autoclass:: diff_diff.StuteJointResult
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

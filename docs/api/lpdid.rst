Local Projections Difference-in-Differences
===========================================

Local Projections DiD (LP-DiD) estimator for staggered event studies, from
Dube, Girardi, Jordà & Taylor (2025). Absorbing treatment by default, with
optional non-absorbing (reversible) treatment via ``non_absorbing``.

LP-DiD estimates a separate regression at each event-time horizon ``h`` of a
long difference of the outcome (``y_{i,t+h} - y_{i,t-1}``) on the
treatment-switch indicator, restricted to a flexible "clean control" sample of
newly-treated observations and not-yet-treated controls. Excluding
already-treated units from the control group removes the negative-weighting
bias of naive two-way fixed effects, so the default (variance-weighted)
estimand is a strictly non-negatively-weighted average of cohort effects.

.. note::

   Treatment is binary. By default (``non_absorbing=None``) the estimator
   follows the **absorbing main path**: once switched on, treatment stays on,
   and panels where a unit's treatment turns off are rejected. Non-absorbing
   (switch on/off) treatment is supported via ``non_absorbing="first_entry"``
   (Eq. 12, the effect of entering for the first time and staying treated) or
   ``non_absorbing="effect_stabilization"`` (Eq. 13, which requires
   ``stabilization_window=L`` and lets units whose treatment has been stable for
   at least ``L`` periods serve as clean controls — feasible with few or no
   never-treated units). Non-absorbing modes require a gap-free panel within
   each unit's observed span and cover the entry-effect estimands. The
   non-absorbing entry-effect paths are R-parity-validated against an independent
   ``fixest::feols`` reconstruction of the paper's Eq. 12/13 and anchored against
   the authors' Stata ``lpdid`` package end-to-end — ``first_entry`` (Eq. 12) on
   all surfaces including placebos and both pooled windows;
   ``effect_stabilization`` (Eq. 13) at post horizons + pooled post on a
   convention-neutral subsample. Outside that anchor sit the Eq. 13
   placebo/pooled-pre inference (the package builds placebo samples with a
   different window construction) and full-panel Eq. 13 inference (the two
   implementations' boundary/re-entry sample conventions differ there; the
   subsample is what makes the samples coincide) - see Deviation 4 in the
   *LPDiD* section of the :doc:`Methodology Registry </methodology/REGISTRY>`.
   The Appendix-C exit-event dynamics and the non-absorbing
   regression-adjustment path are not implemented.
   Complex-survey designs (probability weights + stratified-PSU
   Taylor-linearization standard errors with optional finite-population
   correction and lonely-PSU handling) are supported on the variance-weighted
   default path via the ``survey_design`` argument to ``fit()`` (pass a
   :class:`~diff_diff.SurveyDesign`); ``df = n_PSU - n_strata``. PSUs without a row at
   a horizon stay in the design there (except with ``cluster=False`` and no PSU
   column, where each row is its own PSU). The
   reweighted / regression-adjustment path, replicate-weight designs, and
   non-pweight (fweight/aweight) types are not supported with a survey
   design. A treated entry of positive weight needs a clean control of positive
   weight in the same event period. The fit warns and leaves out entries
   without one. If no treated entry of positive weight remains, the effect and
   its inference are ``NaN``. Entries left out for this reason, and entries of
   weight zero such as a cohort outside the subpopulation, still count in the
   design. An event period or horizon without any clean control row is handled
   as in a fit without weights. So is a pooled window in which some horizon has
   no treated or no clean control row: it raises ``ValueError``.
   Covariates and absorbed fixed
   effects are supported; under ``reweight=False`` they enter by direct
   inclusion, which preserves the non-negative weighting result only under
   homogeneous covariate effects (online Appendix B.2.2) — the
   regression-adjustment path (``reweight=True``) is preferred for
   covariate-adjusted designs (it does not auto-switch; the default remains
   ``reweight=False``, which emits the warning). With direct inclusion, if the
   treatment entry is collinear with the other regressors on observations of
   positive weight, the affected horizon or pooled effect and its inference
   are ``NaN``. A redundant regressor that does not confound the treatment
   leaves the effect identified. ``rank_deficient_action="warn"`` warns about
   the unidentified effect; ``"silent"`` suppresses that warning and ``"error"``
   raises on rank deficiency. With direct inclusion, a regression with more
   columns than rows raises ``ValueError``. When there are no more rows than
   columns, dummies of ``absorb=`` that repeat other dummies, as with nested
   effects, are dropped first, and ``"warn"`` says so (not with ``"error"``).
   With ``reweight=True``, the fit checks that the clean controls cover the
   treated entries' covariates and absorbed effects before dropping redundant
   columns. Treated entries in a region without clean controls are left out with a
   warning. If the clean controls do not cover the remaining entries, the horizon
   or pooled window is ``NaN`` with a warning, because its number would depend on
   how the covariates are written. When the controls provide coverage, nested
   effects such as city and state can be absorbed even if there are more columns
   than controls: the fit then drops dummies that repeat others. A covariate that
   is still a combination of the other columns raises ``ValueError`` there, and
   ``rank_deficient_action="error"`` still raises on rank deficiency. The ``time`` column must be
   numeric with integer-spaced periods (long differences use ``t-1`` / ``t+h``
   arithmetic on the labels); map irregular or datetime periods to consecutive
   integers first. The *LPDiD* section of the :doc:`Methodology Registry </methodology/REGISTRY>` gives the full
   contract.

**When to use LPDiD:**

- Staggered, **absorbing** adoption where you want a fast, transparent,
  regression-based event study free of negative weighting
- You want both a dynamic event-study path and a single pooled pre/post ATT
- You want to flexibly choose the pretreatment base period (first-lag or
  premean-differenced) or hold the post-treatment sample composition fixed across post horizons
- You want an estimator that is numerically equivalent to Callaway-Sant'Anna
  (reweighted) or to a Cengiz et al. (2019)-style stacked regression
  (variance-weighted), but much faster

**One unit on a side.** A horizon or pooled window whose treated entries, or whose clean controls
at the event periods with treated entries, are a single unit or cluster keeps its estimate and has
NaN inference, with one ``UserWarning`` per fit: the data do not show how that side varies. With
``reweight=True`` one event period with a single clean control is enough, and so is one value of an
absorbed effect or covariate, such as a city whose only clean control is one unit: the regression
fits that unit exactly. (At horizon 0 with the default baseline, the treated units of the city can
be controls too in the periods before they adopt, except with ``control_group="never_treated"``.) To get a standard error, absorb a coarser effect or merge the city with
another one, or use ``cluster=`` on the city or a coarser level: the noise of the control is then in
the score of its city. Matched pairs of one treated unit and one control per city keep their
standard error with the default clusters too. With a ``cluster=`` that cuts across cities, such as an
office that has the only controls of two cities, or a control of one city and treated units of
another, it is usually withheld.
Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt.

**Reference:** Dube, A., Girardi, D., Jordà, Ò., & Taylor, A. M. (2025). A Local
Projections Approach to Difference-in-Differences. *Journal of Applied
Econometrics*, 40(7), 741-758.

.. module:: diff_diff.lpdid

LPDiD
-----

Main estimator class for Local Projections Difference-in-Differences.

.. autoclass:: diff_diff.LPDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~LPDiD.fit
      ~LPDiD.get_params
      ~LPDiD.set_params

LPDiDResults
------------

Results container for LP-DiD estimation (event-study and pooled tables).

.. autoclass:: diff_diff.lpdid_results.LPDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~LPDiDResults.summary
      ~LPDiDResults.print_summary
      ~LPDiDResults.to_dataframe
      ~LPDiDResults.to_dict

Example Usage
-------------

Basic usage (LP-DiD takes a binary, absorbing treatment indicator)::

    from diff_diff import LPDiD, generate_staggered_data

    data = generate_staggered_data(n_units=300, n_periods=12,
                                   cohort_periods=[4, 7, 10], seed=42)
    # Binary absorbing indicator: 1 from a unit's first treated period onward.
    data["treated"] = (data["period"] >= data["first_treat"]).astype(int)

    lp = LPDiD(pre_window=5, post_window=4)
    results = lp.fit(data, outcome="outcome", unit="unit",
                     time="period", treatment="treated")
    results.print_summary()
    print(results.event_study)   # per-horizon coefficients
    print(results.pooled)        # pooled pre (placebo) / post (ATT) rows

Equally-weighted ATT (numerically equivalent to Callaway-Sant'Anna)::

    lp_rw = LPDiD(pre_window=5, post_window=4, reweight=True)
    results_rw = lp_rw.fit(data, outcome="outcome", unit="unit",
                           time="period", treatment="treated")
    print(f"Variance-weighted ATT: {results.att:.4f} (SE={results.se:.4f})")
    print(f"Equally-weighted ATT:  {results_rw.att:.4f} (SE={results_rw.se:.4f})")

Premean-differenced base period and fixed-composition sample::

    lp_pmd = LPDiD(pre_window=5, post_window=4, pmd="max", no_composition=True)
    results_pmd = lp_pmd.fit(data, outcome="outcome", unit="unit",
                             time="period", treatment="treated")

Non-absorbing (reversible) treatment — units may switch on and off. Use
``effect_stabilization`` (Eq. 13) when there are few or no never-treated units,
so that units whose treatment has been stable for ``L`` periods can serve as
clean controls::

    # `treated` here is a non-absorbing 0/1 indicator that can turn on and off.
    lp_na = LPDiD(pre_window=3, post_window=4,
                  non_absorbing="effect_stabilization", stabilization_window=5)
    results_na = lp_na.fit(panel, outcome="y", unit="unit",
                           time="t", treatment="treated")

Comparison with Other Staggered Estimators
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 27 27 26

   * - Feature
     - LPDiD
     - CallawaySantAnna
     - ImputationDiD
   * - Approach
     - Per-horizon long-difference LP regression on clean controls
     - Separate 2x2 DiD aggregation
     - Impute Y(0) via FE model
   * - Treatment
     - Binary; absorbing or non-absorbing (``non_absorbing=``)
     - Binary, absorbing
     - Binary, absorbing
   * - Default estimand
     - Variance-weighted ATT (non-negative weights)
     - Equally-weighted ATT
     - Equally-weighted ATT
   * - Equivalences
     - Reweighted == CS; variance-weighted == Cengiz (2019)-style stacking (not ``diff_diff.StackedDiD``, which is Wing et al. 2024 Q-weights); PMD single-cohort == BJS
     - Baseline
     - == reweighted PMD LP-DiD (single cohort)
   * - Covariates
     - Supported (regression adjustment preferred; direct inclusion under homogeneity)
     - Supported (OR, IPW, DR)
     - Supported
   * - Inference
     - Cluster-robust at unit (default)
     - Multiplier bootstrap
     - Influence-function cluster variance
   * - Speed
     - Very fast (stack of small OLS fits)
     - Slower (pairwise group-time)
     - Fast

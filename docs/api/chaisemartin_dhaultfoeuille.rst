de Chaisemartin-D'Haultfœuille (dCDH) DiD
============================================

The most general estimator in diff-diff for **non-absorbing (reversible)
treatments** — treatment may switch on AND off over time, with explicit
joiner/leaver decomposition and multi-horizon dynamics. (:class:`~diff_diff.LPDiD`
and :class:`~diff_diff.TROP` also support non-absorbing treatment under stronger
assumptions; see their ``non_absorbing`` parameters.)

This module implements the methodology from de Chaisemartin & D'Haultfœuille
(2020/2022). The estimator ships the contemporaneous-switch path ``DID_M``
(the default); the full multi-horizon event study ``DID_l`` for ``l = 1..L_max`` via the ``L_max`` parameter, with normalized
estimator ``DID^n_l``, cost-benefit aggregate ``delta``, dynamic placebos
``DID^{pl}_l``, and simultaneous confidence bands (Bonferroni); residualization-style
covariate adjustment (``covariates``); group-specific linear trends
(``trends_linear``); state-set-specific trends (``trends_nonparam``);
heterogeneity testing; non-binary treatment; HonestDiD sensitivity
integration on placebos; survey support via Taylor-series linearization
(pweight + strata/PSU/FPC); and per-path event-study disaggregation via
``by_path=k`` (mirrors R ``did_multiplegt_dyn(..., by_path=k)``,
including per-path backward placebos and per-path
simultaneous bands when ``n_bootstrap > 0`` — Python-only extension
beyond R, which provides no joint bands at any surface) or via
``paths_of_interest=[(...), ...]`` for an explicit user-specified
path subset (Python-only API; mutex with ``by_path``). ``by_path``
supports binary or integer-coded discrete (D in Z) treatment, and
composes with ``survey_design`` for analytical Binder TSL SE and
replicate-weight bootstrap variance (multiplier bootstrap under
survey + by_path remains gated; no R parity since R
``did_multiplegt_dyn`` does not support survey weighting). ``by_path``
and ``paths_of_interest`` also compose with ``heterogeneity="<col>"``:
per-path heterogeneity coefficient surfaces on
``results.path_heterogeneity_effects`` (mirrors R
``did_multiplegt_dyn(..., by_path, predict_het)`` per-by_level). When
combined with ``placebo=True``, heterogeneity is also computed on
backward (placebo) horizons and surfaced under negative-int keys —
both globally on ``results.heterogeneity_effects[-l]`` and per-path
on ``results.path_heterogeneity_effects[path][-l]``;
``to_dataframe(level="by_path")`` placebo rows have populated ``het_*``
columns. ``survey_design + placebo + heterogeneity`` emits a
``UserWarning`` at fit-time and falls back to forward-horizon-only
heterogeneity until the pre-period cell allocator is derived; forward-
horizon ``predict_het + survey_design`` continues to work unchanged.

The estimator:

1. Aggregates individual-level panel data to ``(group, time)`` cells
2. Drops a group's periods from the point where its treatment has been both
   above and below its first-period value (``drop_larger_lower=True``; see
   the note below). On-off groups with binary treatment lose nothing
3. Excludes singleton-baseline groups from the variance computation only (footnote 15 of the dynamic paper)
4. Computes per-period joiner (``DID_{+,t}``) and leaver (``DID_{-,t}``)
   contributions via Theorem 3 of the AER 2020 paper
5. Aggregates them into ``DID_M``, the joiners-only ``DID_+``, and the
   leavers-only ``DID_-``
6. Computes the single-lag placebo ``DID_M^pl``
7. When ``L_max`` is set: computes per-group ``DID_{g,l}`` building blocks,
   multi-horizon ``DID_l``, dynamic placebos ``DID^{pl}_l``, normalized
   ``DID^n_l``, and (for ``L_max >= 2``) the cost-benefit aggregate ``delta``
8. Optionally computes the TWFE decomposition diagnostic from Theorem 1
   (per-cell weights, fraction negative, ``sigma_fe``)
9. Inference uses the cohort-recentered analytical plug-in variance from
   Web Appendix Section 3.7.3 of the dynamic paper, optionally
   complemented by a multiplier bootstrap clustered at the group level
   (under ``survey_design`` with one multiplier per PSU, drawn within strata
   and scaled by ``fpc``, so that its SE is the analytical survey SE up to
   simulation error)
   (with simultaneous confidence bands when ``L_max >= 2``). With
   ``trends_nonparam`` the variance cohorts include the state set, and a group
   alone in its set cohort (or a set cohort that lies in one survey PSU) is
   centered on the same cohort in all sets, if there is one
10. The variance of each effect (horizons, placebos, ``delta``, paths,
    ``DID_M``) is corrected for cohort means that are estimated from few groups
    (with ``survey_design``, from few or unequal PSUs), and p-values and
    intervals use the t distribution with the Satterthwaite degrees of freedom
    of that effect (``results.event_study_df``), also with ``n_bootstrap > 0``,
    where the bootstrap supplies the standard error only. The
    simultaneous band over the horizons (``n_bootstrap > 0``) uses the
    Bonferroni critical value: the t quantile at ``alpha / (2 m)`` for the
    ``m`` horizons in the band, with the smallest of their degrees of freedom.
    The band is as reliable as the pointwise intervals; a band from the
    bootstrap maximum covers too rarely when there are few groups or PSUs

.. note::

   **A cohort with a single group.** The standard error is usually built from the
   differences between the groups of a cohort: groups with the same first-period
   treatment and the same date and direction of the first change (groups that
   never change form cohorts too). A group that is the only one of its cohort to
   contribute to an effect does not show how much it varies. The standard error of
   such an effect is instead built from leaving out one group at a time (in survey
   fits one PSU) and estimating again, covariate slopes included. This is computed
   in closed form (only a covariate regression is sometimes fitted again), so it
   costs little. It is this library's extension of the paper, and cautious: in
   simulations with 10 to 40 groups, 95% intervals covered 98-99% on average over the
   effects of which cohort means miss more than 20% of the variance. Among all effects
   with such a group, single cases were lower: 93% for ``DID_M`` with 40 groups, 91%
   for ``delta`` with rare 0/1 outcomes. Such an effect has a larger standard error
   than one in which each cohort has two groups, by 50-70% with 10 groups and 10-25%
   with 40. The other limits are in the :doc:`Methodology Registry </methodology/REGISTRY>`.

   **When a standard error is NaN.** When nothing is left to estimate without one
   of the groups, such as a single never-treated group that all switchers are
   compared with, the fit keeps the estimate, sets its standard error,
   t-statistic, p-value, interval and band to NaN, and warns with the names of the
   effects. ``summary()``, ``to_dataframe()`` (column ``inference_note``;
   ``attrs["inference_notes"]`` for ``level="event_study"``),
   ``results.inference_notes`` and the reports give the reason. A cumulated
   ``trends_linear`` effect also has no standard error when any of its components
   has none, unless its own comes from leaving out one group at a time; the cost-benefit ``delta`` can have one although one of its horizons
   has none. More switchers or more comparison groups help. In survey designs in
   which PSUs change within groups, leaving out one PSU is not possible: there an
   effect has no standard error when cohorts that lie in one PSU carry more than
   20% of its variance.

   **When an interval is very wide.** When most of the variance comes from
   two or three groups, an effect has about one or two degrees of freedom. An
   example is an effect with many switchers and two or three comparison groups:
   the 95% critical value is then close to 12.7 or 4.3 instead of 1.96, and the
   interval says little about the size of the effect. Its coverage also depends on the outcomes. In simulations with normal
   errors of equal variance and 100 switchers on one date, 95% intervals covered
   in 99% of the draws with two comparison groups and in 96% with three. With
   outcome changes that take two values (0 or 1, with a mean of 0.25) they
   covered in only 57% with three comparison groups, 66% with four and 93% with
   ten, because so few groups often all show the same value.

**When to use ChaisemartinDHaultfoeuille:**

- Treatment can switch on **and** off over time (e.g., marketing campaigns,
  seasonal promotions, on/off policy cycles)
- You need separate joiners (``DID_+``) and leavers (``DID_-``) views, plus
  the aggregate ``DID_M``
- You want a built-in placebo and a TWFE decomposition diagnostic computed
  on the data you pass in (pre-filter) for direct comparison against
  ``DID_M``. The fitted TWFE diagnostic uses the FULL pre-filter cell
  sample (matching :func:`twowayfeweights`); when ``fit()`` drops groups
  (interior period gaps, or a covariate adjustment that cannot be estimated
  for their first-period treatment), a ``UserWarning`` is emitted to make
  the divergence from the post-filter ``DID_M`` sample explicit. The ``Note (TWFE diagnostic sample contract)`` in the
  *ChaisemartinDHaultfoeuille* section of the :doc:`Methodology Registry </methodology/REGISTRY>` gives the
  rationale.
- You want a Python implementation whose dynamic horizon-one point estimate
  (``L_max >= 1``, ``event_study_effects[1]``) matches R ``DIDmultiplegtDYN``
  in fits without covariates or trends, on balanced, unweighted,
  cell-aggregated input, with any number of treatment changes per group (the
  default ``DID_M`` is a different estimand, see the first note below; the :doc:`Methodology Registry </methodology/REGISTRY>` documents the
  deviations on individual-level inputs with uneven cell sizes)

.. note::

   **Choosing between ``DID_M`` and** ``L_max``. Plain ``fit()`` reports
   ``DID_M``. It averages over every switch in the panel, not only each
   group's first, and compares each with groups whose treatment stays the
   same between the two periods. That assumes past treatment has no lasting
   effect. Switches in a period without such controls count as zero, with a
   warning. That pulls ``DID_M`` toward zero, away from the average over the
   switches that have controls. This is common when groups switch off together:
   in a panel where every effect is 2, ``DID_M`` can be 1.

   Pass ``L_max=1`` or more when past treatment may still matter or when that
   warning appears. ``DID_l`` follows each group from its first switch and
   compares it with groups that have the same first-period treatment and have
   not switched yet. Switchers without such a control are left out.

.. note::

   ``drop_larger_lower=True`` (the default, as in R ``DIDmultiplegtDYN``)
   drops a group's periods from the point where its treatment has been both
   above and below its first-period value. Its earlier periods stay in the
   sample. This never happens with binary treatment, so on-off groups such as
   ``0 -> 1 -> 0`` are kept. With non-binary treatment, ``1 -> 2 -> 0`` loses
   its last period. A warning reports what was dropped, and
   ``results.n_groups_dropped_crossers`` counts the groups.
   ``drop_larger_lower=False`` keeps those periods; estimates for such groups
   can then differ from R's.

.. versionchanged:: 4.2

   The default used to drop every group whose treatment changes more than
   once. Those groups now stay in the sample, so estimates change on panels
   that have them. ``n_groups_dropped_crossers`` now counts the groups that
   lost at least one period. ``by_path``, ``paths_of_interest`` and
   ``design2`` no longer require ``drop_larger_lower=False``.

The remaining staggered estimators in diff-diff (:class:`~diff_diff.CallawaySantAnna`,
:class:`~diff_diff.SunAbraham`, :class:`~diff_diff.ImputationDiD`,
:class:`~diff_diff.TwoStageDiD`, :class:`~diff_diff.EfficientDiD`,
:class:`~diff_diff.WooldridgeDiD`) assume treatment is **absorbing** —
once treated, stays treated. ``ChaisemartinDHaultfoeuille`` is the most general
option for non-absorbing treatments; :class:`~diff_diff.LPDiD`
(``non_absorbing="first_entry"`` / ``"effect_stabilization"``) and
:class:`~diff_diff.TROP` (``non_absorbing=True``, under a no-dynamic-effects
assumption) also support non-absorbing treatment.

**Panel requirements (deviation from R DIDmultiplegtDYN):**

- Every group must have an observation at the **first global period**
  (the panel's earliest time value). Groups missing this baseline raise
  ``ValueError`` with the offending group IDs.
- Groups with **interior period gaps** (missing observations between
  their first and last observed period) are dropped with a
  ``UserWarning``.
- **Terminal missingness** (groups observed at the baseline but missing
  one or more later periods - early exit / right-censoring) is supported.
  The group contributes from its observed periods only, masked out of
  the missing transitions by the per-period ``present`` guard in the
  variance computation.
- This is a documented deviation from R ``DIDmultiplegtDYN``, which
  supports unbalanced panels with missing-treatment-before-first-switch
  handling. **Workaround:** pre-process your panel to back-fill the
  baseline (or drop late-entry groups before fitting), or use R. The
  ``Note (deviation from R DIDmultiplegtDYN)`` in the :doc:`Methodology Registry </methodology/REGISTRY>` gives the
  rationale and the exact defensive guards that make terminal missingness
  safe.

**References:**

- de Chaisemartin, C. & D'Haultfœuille, X. (2020). Two-Way Fixed Effects
  Estimators with Heterogeneous Treatment Effects. *American Economic
  Review*, 110(9), 2964-2996.
- de Chaisemartin, C. & D'Haultfœuille, X. (2022, revised July 2023).
  Difference-in-Differences Estimators of Intertemporal Treatment
  Effects. NBER Working Paper 29873.

ChaisemartinDHaultfoeuille
--------------------------

Main estimator class for de Chaisemartin-D'Haultfœuille (dCDH) DiD estimation.
The alias :class:`~diff_diff.DCDH` is also available.

.. autoclass:: diff_diff.ChaisemartinDHaultfoeuille
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~ChaisemartinDHaultfoeuille.fit
      ~ChaisemartinDHaultfoeuille.get_params
      ~ChaisemartinDHaultfoeuille.set_params

ChaisemartinDHaultfoeuilleResults
---------------------------------

Results container for dCDH estimation.

.. autoclass:: diff_diff.ChaisemartinDHaultfoeuilleResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~ChaisemartinDHaultfoeuilleResults.summary
      ~ChaisemartinDHaultfoeuilleResults.print_summary
      ~ChaisemartinDHaultfoeuilleResults.to_dataframe

DCDHBootstrapResults
--------------------

Multiplier-bootstrap inference results, populated when ``n_bootstrap > 0``.

.. autoclass:: diff_diff.DCDHBootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Standalone TWFE Decomposition Diagnostic
----------------------------------------

The TWFE decomposition diagnostic from Theorem 1 of de Chaisemartin &
D'Haultfœuille (2020) is also available as a standalone function for
users who want the diagnostic without fitting the full estimator. It
returns per-cell weights, the fraction of treated cells with negative
weights, and ``sigma_fe`` — the smallest standard deviation of per-cell
treatment effects that could flip the sign of the plain TWFE coefficient.

.. autofunction:: diff_diff.twowayfeweights

.. autoclass:: diff_diff.TWFEWeightsResult
   :no-index:
   :members:

Example Usage
-------------

Basic usage with reversible treatment::

    from diff_diff import ChaisemartinDHaultfoeuille
    from diff_diff.prep import generate_reversible_did_data

    data = generate_reversible_did_data(
        n_groups=80, n_periods=6, pattern="single_switch", seed=42,
    )

    est = ChaisemartinDHaultfoeuille()
    results = est.fit(
        data,
        outcome="outcome",
        unit="group",
        time="period",
        treatment="treatment",
    )
    results.print_summary()

Joiners and leavers views::

    print(f"DID_M (overall):  {results.att:.3f}")
    print(f"DID_+ (joiners):  {results.joiners_att:.3f}")
    print(f"DID_- (leavers):  {results.leavers_att:.3f}")
    print(f"Placebo (DID^pl): {results.placebo_effect:.3f}")

Per-period decomposition::

    for t, cell in results.per_period_effects.items():
        print(
            f"t={t}: DID+={cell['did_plus_t']:.3f} "
            f"({cell['n_10_t']} joiners, {cell['n_00_t']} stable_0 controls)"
        )

Multiplier bootstrap inference (the ``Note (bootstrap inference surface)`` in the
:doc:`Methodology Registry </methodology/REGISTRY>` gives the full contract)::

    est = ChaisemartinDHaultfoeuille(
        n_bootstrap=999, bootstrap_weights="rademacher", seed=42,
    )
    results = est.fit(
        data, outcome="outcome", unit="group",
        time="period", treatment="treatment",
    )
    # When n_bootstrap > 0, the standard errors come from the bootstrap.
    # t-statistics, p-values and intervals combine them with the t
    # distribution, as without a bootstrap.
    print(f"Top-level p-value (bootstrap): {results.p_value:.4f}")
    print(f"Top-level CI (bootstrap):     {results.conf_int}")
    print(f"bootstrap_results.overall_se: {results.bootstrap_results.overall_se:.3f}")
    print(f"bootstrap_results.overall_ci: {results.bootstrap_results.overall_ci}")

Standalone TWFE diagnostic (without fitting the full estimator)::

    from diff_diff import twowayfeweights

    diagnostic = twowayfeweights(
        data, outcome="outcome", unit="group", time="period", treatment="treatment",
    )
    print(f"Plain TWFE coefficient: {diagnostic.beta_fe:.3f}")
    print(f"Fraction of negative weights: {diagnostic.fraction_negative:.3f}")
    print(f"sigma_fe (sign-flipping threshold): {diagnostic.sigma_fe:.3f}")

The ``DCDH`` alias::

    from diff_diff import DCDH

    est = DCDH()  # equivalent to ChaisemartinDHaultfoeuille()

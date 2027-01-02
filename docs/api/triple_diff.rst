Triple Difference (DDD)
=======================

Triple Difference estimator for designs where treatment requires two criteria.

This module implements the methodology from Ortiz-Villavicencio & Sant'Anna (2025),
which correctly handles covariate adjustment in DDD designs. Unlike naive implementations
that difference two DiDs, this approach provides valid estimates when identification
requires conditioning on covariates.

**When to use DDD instead of DiD:**

DDD allows for violations of parallel trends that are:

- Group-specific (e.g., economic shocks affecting treatment states)
- Partition-specific (e.g., trends affecting women everywhere)

As long as these biases are additive, DDD differences them out. The key assumption
is that the *differential* trend between eligible and ineligible units would be
the same across groups.

**Small comparison cohorts (staggered design).** Each ATT(g,t) averages the
comparisons with the not-yet-treated cohorts, with weights that minimize the
estimated variance. That variance is not reliable for a few units, so a comparison
cohort with fewer than 5 units in an eligibility group, plus one per covariate, is
left out while a larger one is there. PSUs count instead of units when the survey
design names them. If every comparison cohort is that small, they are weighted by
size. One warning per fit names the cohorts left out or weighted by size, and
``results.gmm_weights`` has the weights. A cohort left out has 0; a cohort in use
can get 0 too, if the others are far more precise. With covariates, check that the
cohorts in use have values like those of the treated cohort: otherwise the cell
extrapolates, and can be biased if the trend is not linear in the covariate. A cell
with a single usable comparison keeps it with weight 1, however small it is, with a
"Small cell size" warning if an eligibility group has fewer than 5 units (units, also
when PSUs are named). Cells whose own treated cohort has only a few units are not
repaired by this: their standard errors can be far too small.

**Covariates that a comparison group does not cover.** If some treated, eligible
unit has covariate values, or a combination of them, that a comparison group does
not help to predict (for example a region without such units), that comparison has
no estimate. In the 2x2x2 design the ATT is then ``NaN`` with a warning. In the
staggered design the comparison cohort is left out, the cell uses its other
comparison cohorts, and a cell without any is missing from the results; the
warning names them.

**Reference:** Ortiz-Villavicencio, M., & Sant'Anna, P. H. C. (2025). Better Understanding
Triple Differences Estimators. *Working Paper*. `arXiv:2505.09942 <https://arxiv.org/abs/2505.09942>`_

.. module:: diff_diff.triple_diff

TripleDifference
----------------

Main estimator class for Triple Difference designs.

This class serves BOTH triple-difference designs: the 2x2x2 design and the
staggered-adoption design. ``first_treat=`` selects the staggered engine; mixing
the two designs' parameters raises rather than guessing.

.. versionchanged:: 4.0
   ``StaggeredTripleDifference`` was removed: its design is
   ``TripleDifference(...).fit(..., first_treat=...)``, with identical numbers.
   In the 2x2x2 design the post-treatment indicator is ``post=``; passing
   ``time=`` there raises ``ValueError``, because ``time=`` is only the
   calendar-period column of the staggered design. The fit-time
   ``aggregate=`` / ``balance_e=`` keywords were removed in favour of
   post-fit ``res.aggregate(...)``.

A standard error at the rounding level of the outcome
(positive, but at most ``1e-12`` of its largest magnitude, as on data without
noise) is reported as NaN with its t-statistic, p-value and confidence interval,
and one ``RuntimeWarning`` names the affected estimates. The point estimates are
kept. When inference is already NaN because the survey degrees of freedom are
undefined, the standard error is left as computed, without this warning.

.. code-block:: python

   from diff_diff import TripleDifference, generate_ddd_data, generate_staggered_ddd_data

   # 2x2x2 design - columns: outcome, group, partition, time
   df = generate_ddd_data(n_per_cell=100, treatment_effect=2.0, seed=42)
   ddd = TripleDifference(estimation_method="dr")
   res = ddd.fit(df, outcome="outcome", group="group", partition="partition", post="time")

   # staggered adoption - the staggered params are keyword-only
   sdf = generate_staggered_ddd_data(n_units=120, n_periods=8, seed=42)
   sddd = TripleDifference(estimation_method="dr", control_group="not_yet_treated")
   res = sddd.fit(
       sdf,
       outcome="outcome",
       partition="eligibility",
       unit="unit",
       time="period",
       first_treat="first_treat",
   )
   es = res.aggregate("event_study")          # post-fit, no refit
   cohorts = res.aggregate("group")
   eq414 = res.aggregate("simple", weights="event_time")  # paper Eq. 4.14 overall

Both designs return ONE :class:`~diff_diff.TripleDifferenceResults`:
``res.design`` is ``"2x2x2"`` or ``"staggered"``, the canonical ``att`` / ``se`` /
``t_stat`` / ``p_value`` / ``conf_int`` are populated in both, and the staggered
design's event-study and cohort surfaces are post-fit through ``aggregate()``
(``balance_e`` is a keyword of ``aggregate()``). ``cluster=`` gives
Liang-Zeger CR1 in 2x2x2 mode and raises in staggered mode, where unit-level
clustering is available through ``n_bootstrap > 0``.

.. autoclass:: diff_diff.TripleDifference
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~TripleDifference.fit
      ~TripleDifference.get_params
      ~TripleDifference.set_params

TripleDifferenceResults
-----------------------

Results container for Triple Difference estimation - one class for both designs
(``design`` says which). ``aggregate()`` levels: ``'simple'`` (both designs; with
``weights='event_time'`` the paper's Eq. 4.14 overall), ``'event_study'`` and
``'group'`` (staggered design; bootstrapped fits replay the fit-time bootstrap).

.. autoclass:: diff_diff.TripleDifferenceResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~TripleDifferenceResults.summary
      ~TripleDifferenceResults.print_summary
      ~TripleDifferenceResults.to_dict
      ~TripleDifferenceResults.to_dataframe
      ~TripleDifferenceResults.aggregate
      ~TripleDifferenceResults.epv_summary

Estimation Methods
------------------

The estimator supports three estimation methods:

.. list-table::
   :header-rows: 1
   :widths: 15 35 50

   * - Method
     - Description
     - When to use
   * - ``"dr"``
     - Doubly robust
     - Recommended. Consistent if either outcome or propensity model is correct
   * - ``"reg"``
     - Regression adjustment
     - Simple outcome regression with full interactions
   * - ``"ipw"``
     - Inverse probability weighting
     - When propensity score model is well-specified

Example Usage
-------------

Basic usage::

    from diff_diff import TripleDifference, generate_ddd_data

    # Synthetic 2x2x2 DDD sample (repeated cross-section - each row is its own
    # unit): group (0/1), partition (0/1), time (0=pre/1=post)
    data = generate_ddd_data(n_per_cell=100, treatment_effect=2.0, seed=42)

    ddd = TripleDifference(estimation_method='dr')
    results = ddd.fit(
        data,
        outcome='outcome',
        group='group',          # 1=state enacted policy, 0=control state
        partition='partition',  # 1=women (affected by policy), 0=men
        post='time'             # 1=post-policy, 0=pre-policy
    )
    results.print_summary()

With covariates::

    from diff_diff import TripleDifference, generate_ddd_data

    data = generate_ddd_data(
        n_per_cell=100, treatment_effect=2.0,
        add_covariates=True, seed=42,
    )

    ddd = TripleDifference(estimation_method='dr')
    results = ddd.fit(
        data,
        outcome='outcome',
        group='group',
        partition='partition',
        post='time',
        covariates=['age', 'education']
    )

Quick one-call estimation::

    from diff_diff import TripleDifference, generate_ddd_data

    data = generate_ddd_data(n_per_cell=100, treatment_effect=2.0, seed=42)

    results = TripleDifference(estimation_method='dr').fit(
        data,
        outcome='outcome',
        group='group',
        partition='partition',
        post='time',
    )

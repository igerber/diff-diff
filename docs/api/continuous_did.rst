Continuous Difference-in-Differences
=====================================

Continuous DiD estimator for dose-response curves with continuous treatment intensity.

This module implements the methodology from Callaway, Goodman-Bacon & Sant'Anna (2024),
"Difference-in-Differences with a Continuous Treatment" (NBER WP 32117), which:

1. **Estimates dose-response curves**: ATT(d) and ACRT(d) as functions of dose
2. **Computes summary parameters**: Overall ATT (binarized) and ACRT aggregated across doses
3. **Uses B-spline smoothing**: Flexible nonparametric estimation of dose-response functions
4. **Supports multiplier bootstrap**: Standard errors and CIs from the same influence function
   as the analytical route (NaN where a cell's control-side or treated-side variance is not
   identified, e.g. a single control unit, or a treated cohort in one survey PSU). A treated
   unit that the dose regression fits exactly (the only one at its dose level) adds a
   model-based variance for its error. Where a
   few units determine the curve (the highest of skewed doses, an isolated dose), the standard
   errors of ATT(d), ACRT(d) and the overall ACRT are corrected for their leverage, assuming
   the same noise at all doses and, over several post-treatment periods, errors that correlate
   over time in the same way for all units of a cohort. Under a survey design
   with strata, a finite-population correction, PSUs or replicate weights the part of the design
   variance that the residuals miss is added instead, also assuming the same noise at all doses.
   Under these designs the overall ATT, the event study and, in the dose targets, the averages over
   controls, cohorts and treated doses use a delete-one-PSU jackknife (or the replicates), which
   follows a PSU that carries most of a side; with few PSUs the intervals can still under-cover. A cohort with a single treated unit then has no
   standard error for the overall ATT and the event study, and neither has a cell that some
   replicate leaves without treated or control units. The overall ACRT has none either when
   one PSU holds a cohort or, where the slope differs between doses, a replicate leaves it without
   weight.
   Under frequency weights without a PSU each copy of a unit is a PSU, but a cohort whose only treated unit is
   stored once with a frequency above 1 has no standard errors, also with weights only.
   A cohort in one PSU of a census or certainty stratum is exempt (REGISTRY ContinuousDiD Note #21).
5. **Covariate adjustment** (``covariates=``, ``reg`` or ``dr``): ATT(d) averages the effect at dose
   d over the covariates of all treated units. The curve comes from a regression among the treated
   with a separate covariate slope for each dose level or spline term, so it needs enough treated
   units for that: about ``K (1 + p)`` in each cohort's cells for ``K`` spline terms and ``p``
   covariates, and every category present at every discrete dose. What the treated units do not
   identify is NaN, with a warning. That check has a tolerance of about ``1e-6``: at a dose just
   above a spline knot, ATT(d) can be reported although the slope beyond the knot is not
   identified, and is wrong if that slope is about a million times the size of the effects. Targets that need a counterfactual the controls do not identify
   (a covariate collinear among the controls only) are withheld too.

.. note::

   **Identification assumptions.** The dose-response curves ATT(d) and ACRT(d),
   as well as ATT\ :sup:`glob` and ACRT\ :sup:`glob`, require the **Strong Parallel
   Trends (SPT)** assumption — that there is no selection into dose groups based on
   treatment effects. Under the weaker standard Parallel Trends (PT) assumption,
   only the binarized ATT\ :sup:`loc` (``att``) is identified; it equals
   ATT\ :sup:`glob` only when SPT holds. See Callaway, Goodman-Bacon & Sant'Anna
   (2024), Assumptions 1–2.

   With ``covariates=`` both assumptions are conditional on the covariates, and SPT no
   longer makes the two equal. ``att`` averages the effects of the doses units actually
   received. The curve gives each dose the covariates of all treated units, so its
   average over the doses can be another number. They agree, for example, when the doses
   and covariates are unrelated or the effect does not vary with the covariates. ``summary()`` prints
   ``att`` as ``ATT_loc``; the ``att_glob`` column of the group-time table is the same
   comparison for one cohort and period.

**Standard errors at rounding level.** When the model explains the outcome
exactly (for example simulated data without noise), a standard error can be pure
floating-point rounding. A positive standard error of at most ``1e-12`` of the outcome's
largest magnitude (for ACRT, converted to outcome units per dose) is reported as
NaN, with its p-value and confidence interval, and one ``RuntimeWarning`` names
the affected estimates. The point estimates are kept. All doses share one
outcome magnitude (each slope's cutoff converts it to its own dose units), so an extreme outcome level in one dose group (about ``1e11`` times the
noise) withholds inference at the others too; subtracting a constant from that
group's outcomes at every date avoids it. This applies to ``fit()``,
with or without the bootstrap, and to ``aggregate("event_study")``.

**When to use Continuous DiD:**

- Treatment varies in **intensity or dose** across units (not just binary on/off)
- You want to estimate how effects change with treatment dose
- Staggered adoption with heterogeneous dose levels
- You need the full dose-response curve, not just a single average effect

**Data requirements:**

- An **untreated group** (D = 0) must be present in the data
- A **balanced panel** is required (all units observed in all time periods)
- **Dose must be time-invariant** — each unit's dose is fixed across periods
- With several adoption cohorts, the spline ATT(d) and ACRT(d) are not reported at doses outside
  a cohort's dose range (its lowest to highest modelled dose; under a survey design, among units
  with positive weight). The default grid, chosen before the cells are fitted, stops at the
  common range of the cohorts that have a post-treatment period and a base period in the panel
  (one of them whose cells are all skipped can still narrow it; grid points are lost, values are
  not changed). When those ranges do not overlap, the pooled grid is kept, and a dose outside the
  range of a cohort that actually contributes is NaN, with a warning.
  An explicit ``dvals`` value outside the range of a cohort that contributes a post-treatment
  estimate is NaN, with a warning. If a contributing cohort has a single dose, its slope is not
  identified: ACRT(d) and overall ACRT are NaN, with a warning. More generally, a target that a
  contributing cohort's few distinct doses do not identify under the spline (two doses under the
  default cubic) is NaN, with a warning. ATT(d), ACRT(d) and overall ACRT are also NaN, with a
  warning, when a contributing cohort's doses cover too small a share of the pooled range for the
  spline to be fitted (about 1% or less under the default cubic). This check covers curves that vary
  on the scale of the cohort's dose range. A curve with a much narrower spike at a knot, or with
  outcome noise millions of times smaller than the curve, can still be reported from a reduced fit
  with a wrong estimate and interval.
  With ``treatment_type="discrete"`` the cohorts must share their dose levels, and an off-level
  ``dvals`` value raises ``ValueError``

**Reference:** Callaway, B., Goodman-Bacon, A., & Sant'Anna, P. H. C. (2024).
Difference-in-Differences with a Continuous Treatment. *NBER Working Paper* 32117.
`<https://www.nber.org/papers/w32117>`_

.. module:: diff_diff.continuous_did

ContinuousDiD
--------------

Main estimator class for Continuous Difference-in-Differences.

.. autoclass:: diff_diff.ContinuousDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~ContinuousDiD.fit
      ~ContinuousDiD.get_params
      ~ContinuousDiD.set_params

ContinuousDiDResults
--------------------

Results container for Continuous DiD estimation.

.. autoclass:: diff_diff.continuous_did_results.ContinuousDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~ContinuousDiDResults.summary
      ~ContinuousDiDResults.print_summary
      ~ContinuousDiDResults.to_dataframe
      ~ContinuousDiDResults.aggregate

DoseResponseCurve
-----------------

Dose-response curve container for ATT(d) or ACRT(d).

.. autoclass:: diff_diff.continuous_did_results.DoseResponseCurve
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~DoseResponseCurve.to_dataframe

Example Usage
-------------

Basic usage::

    from diff_diff import ContinuousDiD, generate_continuous_did_data

    data = generate_continuous_did_data(n_units=200, seed=42)

    est = ContinuousDiD(n_bootstrap=199, seed=42)
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat',
                      dose='dose')
    results.print_summary()

Accessing dose-response curves (always computed by ``fit()``)::

    # ATT(d) dose-response curve as DataFrame
    att_df = results.dose_response_att.to_dataframe()
    print(att_df[['dose', 'effect', 'se', 'p_value']])

    # ACRT(d) dose-response curve
    acrt_df = results.dose_response_acrt.to_dataframe()

    # Overall summary parameters
    print(f"Overall ATT: {results.att:.3f} (SE: {results.se:.3f})")
    print(f"Overall ACRT: {results.overall_acrt:.3f} (SE: {results.overall_acrt_se:.3f})")

    # Or as post-fit aggregation tables (views - work on any fit):
    dose_table = results.aggregate('dose')      # ATT(d) + ACRT(d) rows
    overall = results.aggregate('simple')       # att + acrt overall rows

Event study aggregation (post-fit)::

    # Dynamic effects (binarized ATT by relative period). On an analytical
    # fit aggregate('event_study') recomputes from the retained kit; on a
    # bootstrapped fit (n_bootstrap > 0) the percentile event study is
    # computed at fit and aggregate('event_study') relays it.
    est_es = ContinuousDiD(seed=42)
    results_es = est_es.fit(data, outcome='outcome', unit='unit',
                            time='period', first_treat='first_treat',
                            dose='dose')
    es = results_es.aggregate('event_study')
    es_df = es.to_dataframe()

Comparison with CallawaySantAnna
--------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Feature
     - ContinuousDiD
     - CallawaySantAnna
   * - Treatment type
     - Continuous dose / intensity
     - Binary (treated / not treated)
   * - Target parameter
     - ATT\ :sup:`loc` (PT); ATT(d), ACRT(d), ATT\ :sup:`glob`, ACRT\ :sup:`glob` (SPT)
     - ATT(g,t), aggregated ATT
   * - Smoothing
     - B-spline basis for dose-response
     - None (nonparametric group-time)
   * - Dose-response curve
     - Yes (full curve with CIs)
     - No
   * - Bootstrap
     - Multiplier bootstrap (optional)
     - Multiplier bootstrap (optional)
   * - Control group
     - never_treated / not_yet_treated / lowest_dose
     - never_treated / not_yet_treated

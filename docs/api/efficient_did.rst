Efficient Difference-in-Differences
====================================

Semiparametrically efficient ATT estimator for staggered adoption designs
from Chen, Sant'Anna & Xie (2025).

This module implements the efficiency-bound-attaining estimator that:

1. **Achieves the semiparametric efficiency bound** for ATT(g,t) estimation on the no-covariate path
2. **Optimally weights** across comparison groups and baselines via the
   inverse covariance matrix Ω*
3. **Supports two PT assumptions**: PT-All (can improve precision in large samples) and
   PT-Post (just-identified, matches CS for post-treatment effects). Under
   PT-All the never-treated comparison enters as one moment, against the first
   period; a post-treatment cell with no other moment coincides with PT-Post
   when PT-Post's baseline ``g - 1 - anticipation`` is also the first period
   (a cohort adopting in the second period, say), and ``hausman_pretest`` is
   inconclusive when every post-treatment cell does. A cohort with no pre-treatment period is
   dropped with a warning under either assumption
4. **Uses EIF-based inference** for analytical standard errors and multiplier
   bootstrap

.. note::

   EfficientDiD supports a doubly-robust covariate path with all nuisances
   estimated nonparametrically: sieve-based propensity score ratios and a
   sieve outcome regression (polynomial basis, AIC/BIC order selection),
   plus the kernel-smoothed conditional covariance. The DR property ensures
   consistency if either the outcome regression or the PS ratio is correctly
   specified, and because the nuisances are growing sieves/kernels the
   covariate path attains the semiparametric efficiency bound asymptotically
   under the paper's regularity conditions (degree 1 reproduces a linear
   working model, and ``sieve_k_max=1`` forces all covariate-path sieves to
   degree 1). Pass column names to the ``covariates``
   parameter on ``fit()``. The *EfficientDiD* section of the
   :doc:`Methodology Registry </methodology/REGISTRY>` gives the full contract.

.. warning::

   **Small groups.** With ``pt_assumption="all"`` the efficient weights are
   estimated from the same units as the effects. ``fit()`` warns when a cohort
   or the control group counts as fewer than ten units, clusters or PSUs,
   allowing for unequal sizes and weights. Standard errors can then still be
   too small, also with the bootstrap. ``pt_assumption="post"`` estimates no
   weights.

**Standard errors with estimated weights.** Under PT-All each unit's influence value uses
weights estimated without that unit, or without its cluster or PSU. Otherwise the weights
fit the noise of the units they are applied to, and with many pre-treatment periods and few
units the standard errors are far too small. The estimates use the full sample. p-values
and confidence intervals come from a t distribution with Welch-Satterthwaite degrees of
freedom: ``results.df_inference`` for the overall ATT, and the ``df`` column of every
``aggregate()`` result. The multiplier bootstrap uses the same influence values, with
percentile intervals. PT-Post and effects with a single comparison have no estimated weights
and keep the normal reference, or the t reference of a survey design. The
:doc:`Methodology Registry </methodology/REGISTRY>` gives the derivation, the simulations and
the limits.

**One cluster or unit on a side.** When the treated or the comparison side of an
estimate is a single cluster or unit, the data do not show how that side varies, and a
standard error would be several times too small. The estimate is kept; its standard
error, t-statistic, p-value and confidence interval are NaN, with a ``UserWarning``, for
the analytical and the bootstrap inference (the draws of a withheld overall ATT are not
stored either). Under PT-All every cohort with an untreated period after the first
serves as a comparison for all estimates, so one such cohort with a single unit
withholds the inference of the whole fit, and the warning names it.
``pt_assumption="post"`` compares with the never-treated units only (with
``control_group="last_cohort"``, together with the last cohort). There a treated cohort
with a single unit withholds just the estimates that rest on that cohort alone, while a
comparison side with a single unit still withholds every estimate. This assumption needs
parallel trends only from the last untreated period on. ``hausman_pretest`` is inconclusive when a compared cohort or the
comparison side is a single cluster or unit; that supports neither assumption. With many
periods and few units per cohort it rejects far too often (29% to 48% at the 5% level with 20
units per cohort and 30 periods), and warns when a compared cohort has fewer than five units
(or clusters) per tested event time. Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt.
Replicate weights are not checked.

Not withheld, with standard errors that are still too small: two units in a
cohort (under PT-All also when it only serves as a comparison), one unit whose weight
dominates its side, and a covariate value that many treated units but only one
comparison unit hold.

**When to use EfficientDiD:**

- Staggered adoption design where you want **maximum efficiency** on the no-covariate path
- You believe parallel trends holds across all pre-treatment periods (PT-All)
- You want tighter confidence intervals than Callaway-Sant'Anna
- You need a formal efficiency benchmark for comparing estimators

For covariate-adjusted designs, the doubly-robust path is consistent under
either outcome-regression or propensity-ratio correctness and attains the
efficiency bound under the paper's regularity conditions, with all nuisances
(sieve propensity ratio, sieve outcome regression, kernel covariance)
estimated nonparametrically.

**Reference:** Chen, X., Sant'Anna, P. H. C., & Xie, H. (2025). Efficient
Difference-in-Differences and Event Study Estimators.

.. module:: diff_diff.efficient_did

EfficientDiD
-------------

Main estimator class for Efficient Difference-in-Differences.

.. autoclass:: diff_diff.EfficientDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~EfficientDiD.fit
      ~EfficientDiD.get_params
      ~EfficientDiD.set_params

EfficientDiDResults
-------------------

Results container for Efficient DiD estimation.

.. autoclass:: diff_diff.efficient_did_results.EfficientDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~EfficientDiDResults.aggregate
      ~EfficientDiDResults.summary
      ~EfficientDiDResults.print_summary
      ~EfficientDiDResults.to_dataframe

   .. rubric:: Attributes

   .. autosummary::

      ~EfficientDiDResults.reference_period

EDiDBootstrapResults
--------------------

Bootstrap inference results for Efficient DiD.

.. autoclass:: diff_diff.efficient_did_bootstrap.EDiDBootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
``fit()`` and ``aggregate()``. ``hausman_pretest()`` leaves out event times at which
both the difference and its standard error are at that level.

Example Usage
-------------

Basic usage::

    from diff_diff import EfficientDiD, generate_staggered_data

    data = generate_staggered_data(n_units=300, n_periods=10,
                                    cohort_periods=[4, 6, 8], seed=42)

    edid = EfficientDiD(pt_assumption="all")
    results = edid.fit(data, outcome='outcome', unit='unit',
                       time='period', first_treat='first_treat')
    results.print_summary()

    # Aggregate post-fit - recomputed from retained EIFs, no refit:
    print(results.aggregate('event_study').to_dataframe())
    print(results.aggregate('group').to_dataframe())
    print(results.aggregate('total').to_dataframe())  # estimator-owned total

PT-Post mode (matches CS for post-treatment ATT)::

    edid_post = EfficientDiD(pt_assumption="post")
    results_post = edid_post.fit(data, outcome='outcome', unit='unit',
                                  time='period', first_treat='first_treat')
    print(f"PT-All ATT:  {results.att:.4f} (SE={results.se:.4f})")
    print(f"PT-Post ATT: {results_post.att:.4f} (SE={results_post.se:.4f})")

Bootstrap inference::

    edid_boot = EfficientDiD(pt_assumption="all", n_bootstrap=999, seed=42)
    results_boot = edid_boot.fit(data, outcome='outcome', unit='unit',
                                  time='period', first_treat='first_treat')
    print(f"Bootstrap SE: {results_boot.se:.4f}")
    print(f"Bootstrap CI: [{results_boot.conf_int[0]:.4f}, "
          f"{results_boot.conf_int[1]:.4f}]")

Comparison with Other Staggered Estimators
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 27 27 26

   * - Feature
     - EfficientDiD
     - CallawaySantAnna
     - ImputationDiD
   * - Approach
     - Optimal EIF-based weighting
     - Separate 2x2 DiD aggregation
     - Impute Y(0) via FE model
   * - PT assumption
     - PT-All (stronger) or PT-Post
     - Conditional PT
     - Strict exogeneity
   * - Efficiency
     - Achieves the semiparametric bound on the no-covariate path; the doubly-robust covariate path attains it too (under regularity conditions) via sieve nuisances
     - Not efficient
     - Efficient under spherical errors
   * - Covariates
     - Supported (doubly robust, sieve-based PS ratio + sieve outcome regression)
     - Supported (OR, IPW, DR)
     - Supported
   * - Bootstrap
     - Multiplier bootstrap (EIF)
     - Multiplier bootstrap
     - Multiplier bootstrap
   * - PT-Post equivalence
     - Matches CS post-treatment ATT(g,t)
     - Baseline
     - Different framework

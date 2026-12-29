Imputation DiD (Borusyak et al. 2024)
=======================================

Efficient imputation estimator for staggered Difference-in-Differences.

This module implements the methodology from Borusyak, Jaravel & Spiess (2024),
"Revisiting Event-Study Designs: Robust and Efficient Estimation",
*Review of Economic Studies*.

The estimator:

1. Runs OLS on untreated observations to estimate unit + time fixed effects
2. Imputes counterfactual Y(0) for treated observations
3. Aggregates imputed treatment effects with researcher-chosen weights

Inference uses the conservative clustered variance estimator from Theorem 3.

With ``covariates``, their coefficients also come from untreated observations. A treated
observation whose covariates these do not help to predict, for example because a covariate
moves only after treatment, gets a NaN effect and is left out of all averages, with a
warning.
The model for the untreated outcome is linear in the
covariates, which must be unrelated to the outcome's shocks in every period and not
affected by treatment.

**When to use ImputationDiD:**

- Staggered adoption settings where parallel trends is credible in **every**
  pre-treatment period. Unbiased under arbitrary treatment-effect heterogeneity,
  and, for an unweighted fit, the minimum-variance linear unbiased estimator
  under spherical errors (equal variance, uncorrelated across units and
  periods)
- When you want to use **all untreated observations** (never-treated +
  not-yet-treated) for maximum efficiency
- As a complement to Callaway-Sant'Anna or Sun-Abraham: if all three agree,
  results are robust; if they disagree, investigate heterogeneity

**Reference:** Borusyak, K., Jaravel, X., & Spiess, J. (2024). Revisiting
Event-Study Designs: Robust and Efficient Estimation. *Review of Economic
Studies*, 91(6), 3253-3285.

.. module:: diff_diff.imputation

ImputationDiD
-------------

Main estimator class for imputation DiD estimation.

.. autoclass:: diff_diff.ImputationDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~ImputationDiD.fit
      ~ImputationDiD.get_params
      ~ImputationDiD.set_params

ImputationDiDResults
--------------------

Results container for imputation DiD estimation.

.. autoclass:: diff_diff.ImputationDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~ImputationDiDResults.aggregate
      ~ImputationDiDResults.summary
      ~ImputationDiDResults.print_summary
      ~ImputationDiDResults.to_dataframe
      ~ImputationDiDResults.pretrend_test

ImputationBootstrapResults
--------------------------

Bootstrap inference results.

.. autoclass:: diff_diff.ImputationBootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Example Usage
-------------

Basic usage::

    from diff_diff import ImputationDiD, generate_staggered_data

    data = generate_staggered_data(n_units=200, seed=42)
    est = ImputationDiD()
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    results.print_summary()

Event study with visualization::

    from diff_diff import ImputationDiD, plot_event_study

    est = ImputationDiD()
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    es = results.aggregate('event_study')   # post-fit
    total = results.aggregate('total')      # estimator-owned total
    plot_event_study(es)

Pre-trend test::

    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    pt = results.pretrend_test(n_leads=3)
    print(f"F-stat: {pt['f_stat']:.3f}, p-value: {pt['p_value']:.4f}")

The leads are measured from the last event time before the treatment (and its
anticipation window) that occurs in the data: -1 on yearly data, -2 on two-year
waves. When some cohorts share no event time with the others, such as two-year
waves with cohorts treated in odd and in even years, each such group of cohorts
has its own reference period and a warning names them. Compare leads within a
group only; the joint test covers the leads of all groups.

``n_leads`` selects the leads of the joint test, and ``horizon_max`` those of the event
study; ``pretrend_test()`` does not use ``horizon_max``. Event times left without a lead
join the baseline. The leads are then measured from the reference period and those event
times pooled by the regression, not from the reference period alone, so a lead can
differ, also in sign, from the one with all leads and between the two outputs.

The joint test needs more clusters (or survey PSUs) than leads. Without
``survey_design=``, a lead regression with a single cluster raises ``ValueError``. When the
covariance of the leads is singular, ``f_stat`` and ``p_value`` are NaN with a
warning; test fewer leads with ``n_leads``.

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
``fit()``, with and without a bootstrap, to ``aggregate()`` and to the leads. With a
withheld lead, ``pretrend_test()`` returns NaN.

**One cluster or unit on a side.** When the treated or the comparison side of an
estimate is a single cluster or unit, the data do not show how that side varies, and a
standard error would be several times too small. The estimate is kept; its standard
error, t-statistic, p-value and confidence interval are NaN, with a ``UserWarning``,
also with a bootstrap. The overall ATT, every event time and every cohort are judged on
their own: the standard error of a cohort with one unit is withheld. The overall ATT keeps
its own when other cohorts add treated units, if both of its sides then rest on several
clusters and units: one treated unit and period whose effect only a single comparison unit can
identify is enough to withhold the averages that contain it. The same holds for the
leads before treatment, and ``pretrend_test()`` returns NaN for ``f_stat`` and ``p_value``
when it includes such a lead. A survey PSU that the
design fixes is exempt, and fits with replicate weights are not checked. Two or three clusters
on a side are not withheld, and their standard errors are still too small. For one treated
unit see :class:`~diff_diff.SyntheticControl`, :class:`~diff_diff.SyntheticDiD` (placebo
variance) or :class:`~diff_diff.LWDiD` with ``vcov_type="classical"``.

Comparison with other estimators::

    from diff_diff import ImputationDiD, CallawaySantAnna, SunAbraham

    # All three should agree under homogeneous effects
    imp = ImputationDiD().fit(data, ...)
    cs = CallawaySantAnna().fit(data, ...)
    sa = SunAbraham().fit(data, ...)

    print(f"Imputation ATT: {imp.att:.3f} (SE: {imp.se:.3f})")
    print(f"CS ATT: {cs.att:.3f} (SE: {cs.se:.3f})")
    print(f"SA ATT: {sa.att:.3f} (SE: {sa.se:.3f})")

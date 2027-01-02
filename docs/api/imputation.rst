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

The data do not always identify every lead. Without never-treated units, unit and period
effects reproduce a linear trend in event time. A lead can also be a period effect by itself:
with one treated cohort whose comparison units enter the panel a period later, the first
period holds rows of that lead only. And a lead can be collinear with a covariate, which then
stays in the model.

Such leads are left out, with a warning that names them and a NaN coefficient. The covariates
come first, then the leads from the one closest to the treatment backwards; a lead that adds
nothing to these is left out. So it is usually the earliest tied leads that are missing, and
the order of the rows and the units of the covariates do not matter. ``pretrend_test()`` tests
the others, and ``n_leads`` and ``df`` in its result count these. Its F statistic and p-value
do not depend on which of the tied leads are left out. (With almost no noise in the outcome,
about 1e-12 of its size, that can decide whether the test is withheld as rounding error.)

The coefficients of single leads do, here and in the event study: they are relative to the
leads left out, which count as zero, so do not read them as changes from the reference period
alone. A deviation at an event time that stays, such as anticipation shortly before the
treatment, appears at its own event time. A deviation at one that is left out moves the
coefficients of the leads that stay. Size and sign follow from how the lead left out depends
on them and on the covariates. With cohorts treated in periods 4, 6 and 8 and no covariates, a
jump of 1 at event time -6 shows as -1 at -4 and -2; in other designs the sign can be the same.

If a lead and the covariates are too close to collinear to be told apart (the smallest
singular value of the scaled design is at most 1e-7), all leads and the test are NaN, with a
warning that names them. A lead that adds less than 1e-9 of its size counts as collinear. With
``rank_deficient_action="silent"`` the results are the same without these warnings; with
``"error"`` a ``ValueError`` is raised in both cases.

.. warning::

   Without never-treated units no choice of ``n_leads`` can detect a trend that is the same
   linear function of event time in every cohort: it equals a common time trend plus unit
   effects. If it goes on after treatment, parallel trends hold and the ATT is not affected. If
   it stops or changes at treatment, the ATT is biased and this test gives no sign of it.
   Linear trends whose slopes differ between cohorts can be detected.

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
when it includes such a lead. Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt.
Fits with replicate weights are not checked. Two or three clusters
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

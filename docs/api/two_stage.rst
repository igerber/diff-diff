Two-Stage DiD (Gardner 2022)
============================

Two-stage residualization estimator for staggered Difference-in-Differences.

This module implements the methodology from Gardner (2022), "Two-stage
differences in differences". The method:

1. Estimates unit + time fixed effects on untreated observations only
2. Residualizes outcomes using the estimated fixed effects, for observations whose
   unit and period are linked through untreated observations
3. Regresses residualized outcomes on treatment indicators (Stage 2)

With ``covariates``, their coefficients also come from untreated observations. A treated
observation whose covariates these do not help to predict, for example because a covariate
moves only after treatment, is left out of Stage 2, with a warning.
The model for the untreated outcome is linear in the
covariates, which must be unrelated to the outcome's shocks in every period and not
affected by treatment.

Inference uses the GMM sandwich variance estimator from Butts & Gardner
(2022) that correctly accounts for first-stage estimation uncertainty.
Point estimates are identical to ImputationDiD (Borusyak et al. 2024);
the key difference is the variance estimator (GMM sandwich vs. conservative).

**When to use TwoStageDiD:**

- Staggered adoption settings where you want **efficient point estimates**
  with variance that accounts for first-stage estimation uncertainty
- When you prefer the GMM sandwich variance over the conservative variance
  used by ImputationDiD — the sandwich estimator can yield tighter
  confidence intervals when first-stage uncertainty is small
- As a robustness check alongside CallawaySantAnna and ImputationDiD:
  if all estimators agree, results are robust; if they disagree, investigate
  treatment effect heterogeneity
- When you need an event study that is **free of TWFE contamination bias**

**One cluster or unit on a side.** When the treated or the comparison side of an
estimate is a single cluster or unit, the data do not show how that side varies, and a
standard error would be several times too small. The estimate is kept; its standard
error, t-statistic, p-value and confidence interval are NaN, with a ``UserWarning``,
also with a bootstrap. The overall ATT, every event time and every cohort are judged on
their own: the standard error of a cohort with one unit is withheld. The overall ATT keeps
its own when other cohorts add treated units, if both of its sides then rest on several
clusters and units: one treated unit and period whose effect only a single comparison unit can
identify is enough to withhold the averages that contain it. The same holds for the
leads before treatment. A lead that the unit and period effects absorb is zero by
construction and has no standard error either. Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt.
Fits with replicate weights are not checked. Two or three clusters
on a side are not withheld, and their standard errors are still too small. For one treated
unit see :class:`~diff_diff.SyntheticControl`, :class:`~diff_diff.SyntheticDiD` (placebo
variance) or :class:`~diff_diff.LWDiD` with ``vcov_type="classical"``.

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
``fit()``, with and without a bootstrap, and to ``aggregate()``.

**Reference:** Gardner, J. (2022). Two-stage differences in differences.
*arXiv:2207.05943*. Butts, K. & Gardner, J. (2022). did2s: Two-Stage
Difference-in-Differences. *R Journal*, 14(3), 162-173.

.. module:: diff_diff.two_stage

TwoStageDiD
------------

Main estimator class for two-stage DiD estimation.

.. autoclass:: diff_diff.TwoStageDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~TwoStageDiD.fit
      ~TwoStageDiD.get_params
      ~TwoStageDiD.set_params

TwoStageDiDResults
------------------

Results container for two-stage DiD estimation.

.. autoclass:: diff_diff.TwoStageDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~TwoStageDiDResults.aggregate
      ~TwoStageDiDResults.summary
      ~TwoStageDiDResults.print_summary
      ~TwoStageDiDResults.to_dataframe
      ~TwoStageDiDResults.to_dict

TwoStageBootstrapResults
------------------------

Bootstrap inference results.

.. autoclass:: diff_diff.TwoStageBootstrapResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Example Usage
-------------

Basic usage::

    from diff_diff import TwoStageDiD, generate_staggered_data

    data = generate_staggered_data(n_units=200, seed=42)
    est = TwoStageDiD()
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    results.print_summary()

Event study with visualization::

    from diff_diff import TwoStageDiD, plot_event_study

    est = TwoStageDiD()
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    es = results.aggregate('event_study')   # post-fit
    total = results.aggregate('total')      # estimator-owned total
    plot_event_study(es)

Comparison with other estimators::

    from diff_diff import TwoStageDiD, CallawaySantAnna, ImputationDiD

    # All three should agree under homogeneous effects
    ts = TwoStageDiD().fit(data, outcome='outcome', unit='unit',
                           time='period', first_treat='first_treat')
    cs = CallawaySantAnna().fit(data, outcome='outcome', unit='unit',
                                time='period', first_treat='first_treat')
    imp = ImputationDiD().fit(data, outcome='outcome', unit='unit',
                              time='period', first_treat='first_treat')

    print(f"Two-Stage ATT: {ts.att:.3f} (SE: {ts.se:.3f})")
    print(f"CS ATT:        {cs.att:.3f} (SE: {cs.se:.3f})")
    print(f"Imputation ATT:{imp.att:.3f} (SE: {imp.se:.3f})")

Estimator Comparison
--------------------

.. list-table:: TwoStageDiD vs. CallawaySantAnna vs. ImputationDiD
   :header-rows: 1
   :widths: 25 25 25 25

   * - Feature
     - TwoStageDiD
     - CallawaySantAnna
     - ImputationDiD
   * - Point estimates
     - Identical to ImputationDiD
     - Group-time ATT(g,t)
     - Identical to TwoStageDiD
   * - Variance estimator
     - GMM sandwich (accounts for first-stage uncertainty)
     - Analytical IF/WIF or multiplier bootstrap
     - Conservative (Theorem 3)
   * - Control group
     - Never-treated + not-yet-treated
     - Never-treated or not-yet-treated
     - Never-treated + not-yet-treated
   * - Efficiency
     - High (uses all untreated obs)
     - Lower (2x2 comparisons)
     - High (uses all untreated obs)
   * - Heterogeneous effects
     - Robust to heterogeneity
     - Robust to heterogeneity
     - Robust to heterogeneity
   * - Covariates
     - Supported
     - Supported (outcome regression or IPW)
     - Supported
   * - Bootstrap
     - Multiplier bootstrap on GMM influence function
     - Multiplier bootstrap (IF/WIF)
     - Multiplier bootstrap

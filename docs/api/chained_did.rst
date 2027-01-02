Chained Difference-in-Differences
=================================

Group-time treatment effects from panels in which units are observed at
different subsets of dates (Bellégo, Benatia and Dortet-Bernadet 2025).

The chained estimator never needs a unit to be observed over the whole window.
For each treated cohort it compares the outcome change of the cohort with that of
never-treated units over every pair of dates at which both are observed, and
chains these comparisons into effects relative to the period before treatment.
A unit seen only at dates 1 and 2 and another seen only at dates 2 and 3 together
identify the change from 1 to 3.

.. warning::

   ``ChainedDiD`` is experimental. It fits the paper's identity-weighting
   variant, not the optimal weighting the paper proposes, so it ignores how
   precisely each pair is measured. Thinly observed pairs can widen intervals,
   and in sparse designs pointwise intervals can under-cover.

.. module:: diff_diff.chained_did

Quick example
-------------

.. code-block:: python

   import numpy as np
   import pandas as pd
   from diff_diff import ChainedDiD

   rng = np.random.default_rng(0)
   rows = []
   for unit in range(600):
       cohort = (0, 3, 4)[unit % 3]
       start = rng.integers(1, 5)  # each unit is observed at two adjacent dates
       for t in (start, start + 1):
           effect = 2.0 if cohort and t >= cohort else 0.0
           rows.append((unit, t, cohort, 0.5 * t + effect + rng.normal()))
   data = pd.DataFrame(rows, columns=["unit", "time", "first_treat", "y"])

   results = ChainedDiD().fit(
       data, outcome="y", unit="unit", time="time", first_treat="first_treat"
   )
   results.print_summary()
   event_study = results.aggregate("event_study")

Assumptions and scope
---------------------

- Treatment is binary and absorbing, with no anticipation. Controls are
  never-treated units: ``first_treat`` is the treatment date, or ``0`` or
  ``np.inf`` for never-treated units. Use ``np.inf`` when time labels go below
  0. Dates must be integer-valued: put fractional dates and treatment dates on
  one fixed integer grid (for example quarters as ``4 * year + quarter`` with
  quarter counted from 0, or tenths of a year times 10), keeping the
  gaps, since event times are date differences. Gaps are allowed. Every treatment date needs a preceding stored date, which is the cohort's
  reference date.
- Parallel trends are assumed from the reference date onwards (conditional on
  covariates when given). Trends before it are left free, so a non-zero
  pre-treatment estimate does not contradict the assumption.
- Whether a unit is observed at both dates of a pair must be unrelated to its
  outcome change over that pair and to the covariates, within each cohort (the
  paper's Missing Trends At Random). Equal observation rates at each date are
  not enough. No
  attrition correction is fitted.
- Every treated unit needs comparable never-treated units: covariate values
  among the treated must also occur among the controls (overlap). The
  propensity logit can fit well when they do not. A warning names the cells
  that use a pair of dates in which at least half of the treated units have a
  covariate value outside the range of the controls. A smaller share, or a gap
  inside the range, gives no warning, so check the covariates yourself as well.
- With covariates, the propensity logit must be correctly specified in the
  columns you supply: include the powers or interactions the selection needs
  (for example both ``x`` and ``x**2``). A well-converged fit does not show
  that it is.
- Covariates are optional, numeric, complete and constant within units. A
  propensity logit is fitted for each pair of dates on the units observed at
  both; the paper fits one per cohort.

Missing outcomes and pair support
---------------------------------

A missing outcome (``NaN``, or ``pd.NA``/``None`` in a nullable or ``object``
column) marks the unit as unobserved at that date. The row is not dropped: the
unit keeps its other dates and stays in the cohort and cluster counts. Infinite
outcomes are refused.

A pair of dates enters only if at least 20 units are observed at both in each
arm and the control weights have an effective sample size of at least 20. A
pair whose propensity fit fails is left out. One warning counts the pairs left
out for too few units, low control effective sample size or a failed fit;
``diagnostics["excluded_links"]`` lists every excluded pair, including pairs
with no observed units in one arm, which do not trigger the warning. An
effect that no remaining chain of pairs reaches is reported as ``NaN`` with
``skip_reason="unsupported_target"``, and a summary that needs it is ``NaN``
too, rather than being averaged over the remaining cells.

Results and inference
---------------------

``group_time_effects[(g, t)]`` holds ``effect``, ``se``, ``t_stat``,
``p_value``, ``conf_int``, ``n_treated``, ``n_control`` and ``skip_reason``
(``None`` when estimable). Cells before the reference date are direct
comparisons with it. The reference cell, at the stored date before ``g``, is 0
with no inference.
``to_dataframe()`` gives one row per cell; its ``skip_reason`` is missing for
an estimable cell (test with ``pd.isna``).

``att`` is the average of post-treatment cells weighted by cohort size, as in
``CallawaySantAnna``'s simple aggregation; it is not one of the paper's own
summary parameters. ``aggregate("event_study")`` averages cells at each event
time and returns an :class:`~diff_diff.EventStudyResults` for
:func:`~diff_diff.plot_event_study`. ``get_aggregation_weights_df()`` shows the
cell weights behind each summary.

Standard errors are analytical. They include the estimated propensity scores
and cohort shares. Without ``cluster`` they are heteroskedasticity-robust at
the unit level; with ``cluster`` they are cluster-robust with the
``K/(K-1)`` correction. Intervals are normal and pointwise at the fit's
``alpha``. When the treated or the never-treated units of a pair of dates are all
in one cluster, or the covariates fit one never-treated unit or cluster exactly,
the data do not show how that side varies: the cells that use the pair, and the
overall ATT and event times over them, keep their estimates and get NaN inference,
with a warning. A cohort that lies entirely in one cluster is treated more leniently: its
cells have NaN inference, but the overall ATT or an event time keeps its standard error if
another of its cohorts has two or more clusters. That standard error misses the variance of
the single cluster, so it is usually too small when few other treated clusters remain.
The check of the covariates can miss nearly collinear ones: a direction in which the
never-treated units vary by less than roughly 1e-7 of the covariates' spread can go unnoticed,
and the standard error is then reported without a warning.
``vcov`` is the joint covariance of all cells, indexed by
``vcov_index``.

Not offered: optimal weighting, bootstrap and simultaneous bands,
not-yet-treated controls, outcome-regression or doubly robust moments,
anticipation, time-varying covariates and survey weights. See the
ChainedDiD section of the methodology registry for the full set of
implementation choices.

.. autoclass:: diff_diff.ChainedDiD
   :no-index:
   :members:
   :inherited-members:

.. autoclass:: diff_diff.ChainedDiDResults
   :no-index:
   :members:
   :inherited-members:

**Standard errors at rounding level.** A positive standard error of at most ``1e-12`` of the
outcome's largest magnitude cannot be told apart from floating-point rounding, as
on simulated data without noise. It is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected
estimates. The point estimates are kept. This applies to
``fit()`` and ``aggregate()``; a withheld cell is also NaN in ``results.vcov``.

Reference
---------

Bellégo, C., Benatia, D., and Dortet-Bernadet, V. (2025).
"The chained difference-in-differences." *Journal of Econometrics*, 248, 105783.
https://doi.org/10.1016/j.jeconom.2024.105783

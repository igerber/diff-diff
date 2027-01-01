Honest DiD
==========

Sensitivity analysis for violations of parallel trends (Rambachan & Roth 2023).

.. module:: diff_diff.honest_did

Overview
--------

The Honest DiD approach provides inference that is robust to violations of the
parallel trends assumption. Instead of assuming parallel trends holds exactly,
it bounds the violation and provides confidence intervals that account for
potential deviations.

Three restriction types are supported:

1. **Relative Magnitudes (ΔRM)**: Post-treatment violations are bounded by
   M̄ times the maximum pre-treatment violation.

2. **Smoothness (ΔSD)**: Bounds on the second differences of the trend violations,
   restricting how much the violation can change between periods.

3. **Smoothness relative to the pre-period (ΔSDRM)**, ``method="combined"``: Post-treatment
   second differences of the violations are bounded by M̄ times the largest pre-treatment one.
   A linear difference in trends is allowed for, and M̄ does not depend on the outcome's units.
   This needs coefficients that are all measured from one reference period
   (``base_period="universal"`` for :class:`~diff_diff.CallawaySantAnna`).
   At least two pre-treatment periods besides the reference are needed.

**The robust interval.** It allows for the sampling error in the pre-treatment coefficients as well
as in the post-treatment ones. For smoothness it is the optimal fixed-length interval of the paper
(``ci_method`` ``"FLCI"``). For the two relative restrictions it is the conditional least-favorable hybrid
interval (``"C-LF"``), the default of the R package: it is usually wider than the identified set plus the
usual margin when the pre-treatment coefficients are noisy, and need not be symmetric around the
estimate. Its coverage rests on the joint covariance of all event-study coefficients. Results that
carry only standard errors, such as those of :class:`~diff_diff.ChaisemartinDHaultfoeuille`, are
treated as uncorrelated, and the interval can then cover less often than its level says.

**Before the study has run.** :meth:`~diff_diff.HonestDiD.power_by_M` plans the
sensitivity analysis for a design that has no outcome yet. Give it a
:func:`~diff_diff.diagnose_design` result run with ``event_study=True`` and it
runs the analysis on the event study of every no-effect placebo draw, then
reports, per ``M``: how often the robust interval excluded zero although no
effect was present, its mean width, the minimum detectable effect, and the
power at an effect size you name. Nothing is approximated by a formula. Rows on
which the interval excludes zero too often are shown with that rate and without
planned numbers. With declared treated units the placebo draws are the
placebo dates, and the size rule uses the effective number of dates; nothing
is planned when the estimator failed a size check of the diagnosis.
The periods must be evenly spaced; for estimators other than ``CallawaySantAnna``,
number them 1, 2, 3, ... before the diagnosis. ``M`` counts per
period of the panel, as in ``fit``.
``fit``, ``sensitivity_analysis`` and ``breakdown_value``
describe an estimate and refuse a placebo event study. See
:doc:`design` and the ``HonestDiD`` section of the methodology registry.

HonestDiD
---------

Main class for computing honest bounds and confidence intervals.

.. autoclass:: diff_diff.HonestDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~HonestDiD.fit
      ~HonestDiD.sensitivity_analysis
      ~HonestDiD.breakdown_value
      ~HonestDiD.power_by_M

Example
~~~~~~~

.. code-block:: python

   from diff_diff import HonestDiD, TwoWayFixedEffects, plot_honest_event_study

   # First fit an event study (TwoWayFixedEffects event-study mode;
   # HonestDiD also accepts the surface directly)
   model = TwoWayFixedEffects()
   results = model.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', event_study=True, time='period',
                       post_periods=[5, 6, 7, 8, 9], reference_period=4)

   # Compute bounds under relative magnitudes restriction
   honest = HonestDiD(method='relative_magnitude', M=1.0)
   bounds = honest.fit(results)

   print(f"Original estimate: {bounds.original_estimate:.3f}")
   print(f"Robust CI: [{bounds.ci_lb:.3f}, {bounds.ci_ub:.3f}]")

   # Compute and plot a pointwise interval for each retained post-period
   bounds = honest.fit(results, event_study=True)
   print(bounds.event_study_bounds)
   plot_honest_event_study(bounds)

The headline interval still describes the scalar target chosen by ``l_vec``
(the equal-weight average by default). The per-period intervals are pointwise,
not simultaneous. Joint coverage across periods can fall below ``1 - alpha``,
and choosing the most favourable period after seeing the intervals has no
coverage guarantee.

The restrictions compare consecutive periods, so the periods used must be evenly spaced.
``fit()`` raises ``ValueError`` when one is skipped (2002, then 2004). Consecutive months,
weekdays and codes such as 202312, 202401 are recognized. Friday to Monday therefore counts
as one step: for a daily panel in which a weekend is missing, use
``pd.PeriodIndex(dates, freq="D")``, which counts every day. If the steps are irregular by
design (survey waves, trading days with holidays), number the periods 0, 1, 2, ... before
the event-study fit. A gap in names such as ``"Jan"`` or ``"wave 1"`` cannot be seen: use
``pd.PeriodIndex(["2024-01", ...], freq="M")``, dates or numbers, or an ordered categorical
that lists all periods.

For event studies of ``CallawaySantAnna`` and ``DMLDiD`` the periods of the fit may be evenly
spaced with any step. A survey held in 2002, 2004, 2006, ... gives the same bounds as the same
data with the waves numbered 1, 2, 3, ... The restrictions count in waves: with
``method="smoothness"``, ``M`` bounds the change of slope from one wave to the next, not from
one year to the next. ``fit()`` raises ``ValueError`` when an event time between two others is
missing or has no standard error, and when the periods are unevenly spaced and the event times
are not 1 apart.

HonestDiDResults
----------------

Results from HonestDiD estimation.

.. autoclass:: diff_diff.HonestDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

SensitivityResults
------------------

Results from sensitivity analysis over a grid of M values.

.. autoclass:: diff_diff.SensitivityResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Restriction Classes
-------------------

DeltaSD
~~~~~~~

Smoothness restriction class.

.. autoclass:: diff_diff.DeltaSD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

DeltaRM
~~~~~~~

Relative magnitudes restriction class.

.. autoclass:: diff_diff.DeltaRM
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

DeltaSDRM
~~~~~~~~~

Smoothness restriction relative to the pre-period, the one of ``method="combined"``.

.. autoclass:: diff_diff.DeltaSDRM
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Convenience Functions
---------------------

compute_honest_did
~~~~~~~~~~~~~~~~~~

Quick computation of honest bounds. Inside an open :class:`~diff_diff.FitLedger`,
or in a project that records, it records one entry, the same as ``HonestDiD(...).fit(results)`` (a call
started from a debugger may not be recorded; see the FitLedger page).
``sensitivity_analysis``, ``breakdown_value``, ``power_by_M`` and
``sensitivity_plot`` each record one entry per call, with the values they
returned; the fits they make inside are not recorded.

.. autofunction:: diff_diff.compute_honest_did

sensitivity_plot
~~~~~~~~~~~~~~~~

Convenience function for sensitivity visualization.

.. autofunction:: diff_diff.sensitivity_plot

Complete Example
----------------

.. code-block:: python

   import numpy as np
   from diff_diff import (
       TwoWayFixedEffects,
       HonestDiD,
       plot_sensitivity,
       plot_honest_event_study,
   )

   # Fit event study (TwoWayFixedEffects event-study mode)
   model = TwoWayFixedEffects()
   results = model.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', event_study=True, time='period',
                       post_periods=[5, 6, 7, 8, 9], reference_period=4)

   # Sensitivity analysis under relative magnitudes
   honest_rm = HonestDiD(method='relative_magnitude', M=1.0)
   sensitivity_rm = honest_rm.sensitivity_analysis(
       results,
       M_grid=np.linspace(0, 2, 21).tolist()
   )

   # Find breakdown value (None, with a warning: not reached by the largest M searched)
   breakdown = honest_rm.breakdown_value(results)
   print(f"Breakdown M̄: {breakdown}")

   # Plot sensitivity
   ax1 = plot_sensitivity(sensitivity_rm)
   ax1.figure.savefig('sensitivity_rm.png')

   # Event study with standard CIs, and beside it the honest CI of the average effect
   bounds = honest_rm.fit(results)
   ax2 = plot_honest_event_study(bounds)
   ax2.figure.savefig('honest_event_study.png')

References
----------

- Rambachan, A., & Roth, J. (2023). A More Credible Approach to Parallel Trends.
  *Review of Economic Studies*, 90(5), 2555-2591.

- Andrews, I., Roth, J., & Pakes, A. (2023). Inference for Linear Conditional Moment Inequalities.
  *Review of Economic Studies*, 90(6), 2763-2791.

- R package: `HonestDiD <https://github.com/asheshrambachan/HonestDiD>`_

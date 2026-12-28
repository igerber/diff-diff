Pre-Trends Power Analysis
=========================

Power analysis for pre-trends tests (Roth 2022).

.. module:: diff_diff.pretrends

Overview
--------

Passing a pre-trends test does not guarantee that parallel trends holds. Roth (2022)
shows that pre-trends tests are often underpowered to detect economically meaningful
violations of parallel trends. This module provides tools to assess:

1. **Power**: The probability of rejecting the null (no pre-trends) given a violation
2. **Minimum Detectable Violation (MDV)**: The smallest violation detectable at target power

Key insights from Roth (2022):

- The usual pre-trends check looks for any individually significant pre-period
  coefficient (the default ``pretest_form="nis"``); a joint Wald test is the
  alternative (``pretest_form="wald"``)
- Standard pre-trends tests often have low power against linear trends
- A "passed" pre-trends test may simply reflect lack of statistical power
- MDV provides the minimum violation the test could have detected

**Before the study has run.** ``PreTrendsPower`` also accepts a design that
has not been run: a :class:`~diff_diff.DesignDiagnosisResults` from
``diagnose_design(..., event_study=True)``, or one entry of its
``event_study_results``. The result is then planned pre-trend power
(``covariance_source == "placebo_draws"``), and
:meth:`~diff_diff.PreTrendsPower.power_by_pre_periods` tabulates it by the
number of pre-periods tested. Planned power is reported for a set of
pre-periods only when the pre-trend test over that set rejected, in the
placebo draws, at the rate the formula assumes; it is available for
``pretest_form="nis"`` only. For a diagnosis with declared treated units
(``treated_units=``) planned power is instead counted over the placebo dates:
each date's pre-trend test, as its fit reports it, accepts a violation on an
interval of its size, power is the share of dates that reject (weaker
direction) and the MDV is exact; ``critical_value`` is then NaN. This holds for
one adoption period and for a rollout in waves; in a rollout the earliest
pre-periods can rest on some of the waves only. It is not
reported when the estimator failed a size check of the diagnosis.
See :doc:`design` for the details.

PreTrendsPower
--------------

Main class for pre-trends power analysis.

.. autoclass:: diff_diff.PreTrendsPower
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~PreTrendsPower.fit
      ~PreTrendsPower.power_curve
      ~PreTrendsPower.power_by_pre_periods
      ~PreTrendsPower.sensitivity_to_honest_did

Example
~~~~~~~

.. code-block:: python

   from diff_diff import TwoWayFixedEffects, PreTrendsPower

   # First fit an event study (TwoWayFixedEffects event-study mode)
   model = TwoWayFixedEffects()
   results = model.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', event_study=True, time='period',
                       post_periods=[5, 6, 7, 8, 9], reference_period=4)

   # Compute pre-trends power for linear violations.
   # Default acceptance region is the Roth (2022) NIS box probability.
   pt = PreTrendsPower(alpha=0.05, power=0.80, violation_type='linear')
   pt_results = pt.fit(results)

   print(f"MDV: {pt_results.mdv:.3f}")
   print(f"Power: {pt_results.power:.2%}")
   print(f"NIS box probability (accept H0): {pt_results.nis_box_probability:.4f}")

   # Select the Wald (noncentral-χ²) acceptance-region form instead of the
   # default NIS box probability. Both forms build the linear violation from
   # the same per-period offsets, so their MDVs are on the same scale.
   pt_wald = PreTrendsPower(
       alpha=0.05, power=0.80, violation_type='linear', pretest_form='wald'
   )

PreTrendsPowerResults
---------------------

Results from pre-trends power analysis.

.. autoclass:: diff_diff.PreTrendsPowerResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

PreTrendsPowerCurve
-------------------

Power curve across violation magnitudes.

.. autoclass:: diff_diff.PreTrendsPowerCurve
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

Convenience Functions
---------------------

compute_pretrends_power
~~~~~~~~~~~~~~~~~~~~~~~

Quick computation of pre-trends power. Inside an open
:class:`~diff_diff.FitLedger`, or in a project that records, this function and ``compute_mdv`` each record
one entry, the same as ``PreTrendsPower(...).fit(results)`` (a call started
from a debugger may not be recorded; see the FitLedger page). ``power_at`` and
``sensitivity_to_honest_did`` each record one entry per call, with what they
returned.

.. autofunction:: diff_diff.compute_pretrends_power

compute_mdv
~~~~~~~~~~~

Compute minimum detectable violation.

.. autofunction:: diff_diff.compute_mdv

plot_pretrends_power
~~~~~~~~~~~~~~~~~~~~

Plot a pre-trends test power curve.

.. autofunction:: diff_diff.plot_pretrends_power

Violation Types
---------------

The module supports several types of pre-trends violations:

**linear**
   Linear trend violations where each pre-period differs from the reference by
   an amount proportional to distance. ``delta[t] = M * (t_ref - t)`` for
   pre-periods: a line through the reference period, so periods on either side
   of an interior reference get opposite signs. ``Period`` labels count the
   frequency's base unit (a ``2M`` grid is measured in months, so the MDV is per
   month). Datetime labels are measured in
   exact elapsed days.

**constant**
   Constant violations where all pre-periods have the same deviation.
   ``delta[t] = M`` for all pre-periods.

**last_period**
   Only the period immediately before treatment is violated.
   ``delta[-1] = M``, all other pre-periods are zero.

**custom**
   User-specified violation pattern via the ``violation_weights`` parameter.
   Accepted by both ``PreTrendsPower`` (constructor kwarg) and the convenience
   helpers ``compute_pretrends_power`` / ``compute_mdv`` (forwarded kwarg).

Wald pretest on a singular covariance
-------------------------------------

With ``pretest_form="wald"``, a pre-period covariance that is numerically
singular (for example fewer clusters than tested pre-period coefficients) has
no defined Wald pretest: power and MDV are NaN and a ``UserWarning`` names
the reason. The same holds for an invalid covariance that reaches the Wald
computation; an event-study container whose covariance fails the shared
integrity checks raises ``ValueError`` before that. Test fewer pre-periods, use more clusters,
or use the default ``pretest_form="nis"``.

Complete Example
----------------

.. code-block:: python

   import numpy as np
   from diff_diff import (
       TwoWayFixedEffects,
       PreTrendsPower,
       compute_mdv,
       plot_pretrends_power,
   )

   # Fit event study (TwoWayFixedEffects event-study mode)
   model = TwoWayFixedEffects()
   results = model.fit(data, outcome='y', treatment='treated',
                       unit='unit_id', event_study=True, time='period',
                       post_periods=[5, 6, 7, 8, 9], reference_period=4)

   # Compute MDV
   mdv = compute_mdv(results, alpha=0.05, target_power=0.80)
   print(f"Minimum Detectable Violation: {mdv:.3f}")

   # Power curve analysis
   pt = PreTrendsPower(alpha=0.05, violation_type='linear')
   curve = pt.power_curve(results, n_points=50)

   # Plot power curve
   ax = plot_pretrends_power(curve)  # target line from the curve
   ax.figure.savefig('pretrends_power.png')

   # Integration with HonestDiD
   sensitivity = pt.sensitivity_to_honest_did(results)

References
----------

- Roth, J. (2022). Pretest with Caution: Event-Study Estimates after Testing
  for Parallel Trends. *American Economic Review: Insights*, 4(3), 305-322.

- R package: `pretrends <https://github.com/jonathandroth/pretrends>`_

See Also
--------

- :doc:`honest_did` - Sensitivity analysis under parallel trends violations
- :doc:`utils` - Standard parallel trends tests

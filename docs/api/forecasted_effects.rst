Forecasted Treatment Effects
============================

The average effect of a launch that reached every unit on the same date, with no untreated
group (Botosaru, Giacomini and Weidner 2027).

Each unit's outcome without the launch is forecast from its own periods before the launch. The
effect is the average of actual minus forecast, over units and over the periods from the launch
on. The interval comes from repeating the calculation at earlier dates, when nothing was
launched, and measuring how far those placebo launches miss zero.

.. warning::

   ``ForecastedTreatmentEffects`` is experimental. Without a comparison group, the estimate
   includes everything else that happened from the launch on. When some units are untreated,
   use a difference-in-differences estimator instead: see :doc:`../choosing_estimator`.

.. module:: diff_diff.forecasted_effects

Quick example
-------------

A new checkout page goes live in all 40 stores in week 101. The true effect is 5.

.. code-block:: python

   import numpy as np
   import pandas as pd
   from diff_diff import ForecastedTreatmentEffects

   rng = np.random.default_rng(1)
   stores, weeks, launch = 40, 104, 101
   level = rng.normal(100, 10, size=(stores, 1))      # each store has its own level
   shared = rng.normal(0, 1, size=(1, weeks))         # weekly shocks that hit every store
   sales = level + shared + rng.normal(0, 2, size=(stores, weeks))
   sales[:, launch - 1:] += 5

   data = pd.DataFrame({
       "store": np.repeat(np.arange(stores), weeks),
       "week": np.tile(np.arange(1, weeks + 1), stores),
       "sales": sales.ravel(),
       "launch_week": launch,
   })

   results = ForecastedTreatmentEffects(forecast_window=8).fit(
       data, outcome="sales", unit="store", time="week", first_treat="launch_week"
   )
   results.print_summary()
   by_week = results.to_dataframe()                     # one row per week since the launch
   misses = results.to_dataframe(level="placebo_dates")  # the launch and the placebo launches

When to trust it
----------------

Four conditions carry the estimate, and data from before the launch cannot prove them:

- **Nothing else moved the outcome from the launch on.** A price change, a holiday or a
  competitor's move in the same weeks is counted as part of the effect.
- **The forecast is right on average.** A trend that ``trend_degree`` misses gives a nonzero
  estimate even when nothing happened. If the same trend was there earlier, the placebo
  launches miss zero in the same direction.
- **The launch date is unrelated to the path the outcome would have taken anyway.** A launch
  timed after unusually bad weeks looks good when sales return to normal, and one timed
  before an expected rise gets the credit for it.
- **There was no effect before the launch.** Early reactions end up in the forecast.

The interval adds a fifth: the periods after the launch are about as hard to forecast as the
earlier ones were. An unusual year breaks it.

``att`` is on the scale of the outcome. For a percentage effect, use the log of a
positive outcome; ``100 * (exp(att) - 1)`` is then the percentage change of the geometric mean.

Settings
--------

``forecast_window`` has no default. A longer window averages out more noise, and a shorter one
follows recent changes of level. ``trend_degree=0`` forecasts the mean of the window; 1 extends
a straight line, and so on up to 5. Higher degrees multiply the noise in the window, so a
forecast that would multiply errors by more than a million is refused.

``season_length`` handles a repeating pattern: with weekly data and ``season_length=52`` the
calculation uses each outcome's change from the same week one year earlier. It must cover the
number of periods averaged. ``horizon_max`` is the last event time in the average, where the
launch period is 0. By default every period from the launch on is used.

Choose the settings before looking at the effect. Trying several and keeping the one with the
smallest p-value makes the interval too optimistic.

Data requirements
-----------------

- One launch date, shared by all units, in ``first_treat``. Several launch dates and
  never-treated units are refused, with a pointer to the estimators that use them.
- Periods one apart. Every unit needs every period from the first one to the last one
  averaged. Nothing is dropped silently: to drop incomplete units, cut the data at the last
  period averaged and call :func:`~diff_diff.balance_panel` with ``method="inner"``.
- ``forecast_window`` plus ``season_length`` periods before the launch for an estimate, and
  ``forecast_window + season_length + 12 * (horizon_max + 1)`` for an interval.
- One unit is enough, for example a national total, with the default standard error.

Standard errors
---------------

``variance_method="placebo_dates"`` (the default) is this library's addition. It takes
non-overlapping placebo launches before the real one and starts from their average squared miss,
which captures the shocks that units share. If the units are more spread out at the launch than
they were at the placebo dates, for example because the effect differs between them, that extra
variance is added. The p-value and the interval use a t distribution with one degree of
freedom per placebo date. That distribution is an approximation, because neighbouring placebo
launches share part of their forecast windows. It also needs misses that are roughly normal. When
they come mostly from rare, lopsided events, such as a single yes/no series or a rare shock that
hits every unit, expect too many false alarms: 10-14% instead of 5% in simulations of one yes/no
series with a mean of 0.1 or 0.15 and one period averaged. Averaging over periods can help the
overall estimate when the periods are not strongly related, but not the rows of the event study,
which cover one period each. More units help only when the events hit units separately.

The interval is for the average effect on the units in your data. It covers the average effect in
a wider population only if units respond independently: when a whole region responds alike, that
shared response is not in the standard error.

With fewer than 12 placebo dates the estimate is reported without a standard error, and a
warning says how much history is missing. A shorter horizon needs less. ``horizon_max=0``, the
launch period alone, needs the least.

``variance_method="cross_sectional"`` is the paper's standard error. It assumes independent
units, so a shock that hits all of them, or a whole region, is left out. It gives a warning and
needs many units: with independent units and no effect, a 5% test gave 39% false alarms for 2 units,
16% for 5, 10% for 10 and about 6% from 20 on. It refuses a single unit.

Both methods fill ``to_dataframe(level="placebo_dates")``, from which each reported standard
error can be recomputed. ``gap`` is the average of actual minus forecast at a date, and
``cross_sectional_se`` is the paper's standard error there.

How well the interval works
---------------------------

The interval was tested on public weekly series. Every week with enough history was treated as
a launch, although nothing was launched, and the outcome was the log of the weekly count,
averaged over four weeks with a yearly season and a 26-week window. A 95% interval should then
exclude zero 5% of the time.

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Data
     - False alarms, placebo dates
     - 30% increase detected
     - False alarms, cross-sectional
   * - New York City crime, 75 precincts, 2006-2025
     - 7.8%
     - 96%
     - 49-60%
   * - US deaths, 53 jurisdictions, 2014-2019
     - 5.1%
     - 100%
     - 49-60%
   * - Walmart unit sales, 68 store departments, 2011-2016
     - 2.5%
     - 100%
     - 49-60%
   * - Seattle crime, 2 police beats
     - 23.6%
     - 62%
     - 30%

The last column gives the range over the first three panels. The interval failed on the Seattle
data, where a filter on low counts left 2 beats. In New York it also gave too many false alarms
in unusual years (31% in 2020, 21% in 2021, 19% in 2012) and at longer horizons (11% at 13
weeks, 13% at 26 weeks, with as few as 6 placebo dates). These runs looked back 104
weeks for each launch and differ slightly from the released calculation, which gives 7.9%, 2.7%,
0.7% and 6.9% false alarms on the four series. Seattle still fails with it, because only 49% of the
30% increases are detected. The scripts and the data are not part of the repository.

Event study and other tools
---------------------------

``aggregate("event_study")`` returns an :class:`~diff_diff.EventStudyResults` with one row for
each period from the launch on. It has no pre-launch rows, so
:class:`~diff_diff.HonestDiD` and :class:`~diff_diff.PreTrendsPower` do not apply.
``BusinessReport`` and ``DiagnosticReport`` refuse these results, because both describe parallel
trends. ``practitioner_next_steps(results)`` has guidance for this design.

The placebo dates here do not overlap, and each counts as one degree of freedom.
:func:`~diff_diff.diagnose_design` also uses placebo dates, for planned studies with an
untreated group; those may overlap, and it reports an effective number instead.

Not offered: staggered launches, an untreated group, covariates, effects before the launch,
clustering, survey weights and the paper's tests of the pre-launch fit.

.. autoclass:: diff_diff.ForecastedTreatmentEffects
   :no-index:
   :members:
   :inherited-members:

.. autoclass:: diff_diff.ForecastedTreatmentEffectsResults
   :no-index:
   :members:
   :inherited-members:

**Standard errors at rounding level.** A positive standard error that cannot be told apart from
floating-point rounding, as on data without noise, is reported as NaN with its t-statistic,
p-value and confidence interval, and one ``RuntimeWarning`` names the affected estimates. The
point estimates are kept.

Reference
---------

Botosaru, I., Giacomini, R., and Weidner, M. (2027). "Forecasted treatment effects with short
panels." *Journal of Econometrics*, 259, 106358.
https://doi.org/10.1016/j.jeconom.2026.106358

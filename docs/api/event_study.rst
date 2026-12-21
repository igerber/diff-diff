Comparing Event Studies
=======================

``event_study`` fits one staggered-adoption estimator and returns its event
study. Every supported estimator takes the same columns and returns the same
table, so you can compare estimators by changing one argument.

.. code-block:: python

   from diff_diff import LPDiD, event_study, generate_staggered_data

   df = generate_staggered_data(n_units=200, n_periods=10, seed=1)
   columns = dict(outcome="outcome", unit="unit", time="period", first_treat="first_treat")

   # By name: class defaults, with pre-period rows reported
   cs = event_study(df, **columns, estimator="CallawaySantAnna")
   bjs = event_study(df, **columns, estimator="ImputationDiD")

   # As an instance: fitted exactly as configured
   lp = event_study(df, **columns, estimator=LPDiD(pre_window=4, post_window=4))

   for label, result in {"CS": cs, "BJS": bjs, "LP-DiD": lp}.items():
       print(label)
       print(result.to_dataframe()[["event_time", "att", "se", "is_reference"]])

The result is an :class:`~diff_diff.EventStudyResults`. Its estimates and
standard errors are those of the estimator's own class.

.. autofunction:: diff_diff.event_study

By name or as an instance
-------------------------

A **name** fits the class defaults with one kind of change: pre-period rows are
reported where a default leaves them out or measures them against a moving
base. ``CallawaySantAnna`` is fitted with ``base_period="universal"``, and
``ImputationDiD`` and ``TwoStageDiD`` with ``pretrends=True``. These settings
do not change the rows from event time 0 on, with one exception for replicate
weights (see the note below). The universal base does need every
cohort to be observed in its base period, the last one before treatment
(earlier with ``anticipation``): without it the fit raises, where a default
``CallawaySantAnna()`` instance can still report the later rows.

An **instance** is fitted exactly as configured. Use one for every other
option: ``alpha``, ``anticipation``, ``cluster``, ``control_group``,
``n_bootstrap`` or the event window. The instance's ``results_`` attribute
holds the class's own results afterwards; for ``LPDiD`` without the pooled
estimates, which are not computed here. A default ``CallawaySantAnna()`` instance
therefore keeps ``base_period="varying"``.

Options that only one class has (``population=`` of ``StackedDiD``, ``ylags=``
of ``LPDiD``, ``exovar=`` of ``WooldridgeDiD``) are not available here. Call the
class for those.

.. note::

   ``ImputationDiD`` cannot compute pre-period rows with a replicate-weight
   survey design. Chosen by name, it is then fitted without them, and a warning
   says so. ``TwoStageDiD`` reports them, with a missing standard error for a
   row that some replicate cannot estimate, such as a far pre-period row that
   rests on one small cohort. The estimates and standard errors of the other
   rows do not change. All rows share one degrees of freedom, though, and a
   pre-period row can lower it when some replicates have a scale of 0, which
   makes the confidence intervals slightly wider.

Event times are differences between period labels. Number the periods
consecutively: with quarters coded ``202304``, ``202401``, the next quarter is
97 periods away.

What still differs
------------------

The tables share a layout, not an estimand. This is what each estimator does
when chosen by name.

.. list-table::
   :header-rows: 1
   :widths: 18 24 18 14 26

   * - Estimator
     - Comparison group
     - Event times
     - Reference row
     - A pre-period row is
   * - ``CallawaySantAnna``
     - Never-treated units
     - All
     - ``-1``, usually
     - Change from the last period before treatment, against the comparison
       group
   * - ``SunAbraham``
     - Never-treated units
     - All
     - ``-1``, usually
     - Same
   * - ``ImputationDiD``
     - All untreated observations, through the fixed-effects model
     - All
     - ``-1``
     - Coefficient on a lead, from a regression on untreated observations only
   * - ``TwoStageDiD``
     - Same as ``ImputationDiD``
     - All
     - ``-1``, set to 0
     - Average first-stage residual. The same observations fitted the first
       stage, so these rows tend to lie closer to zero
   * - ``EfficientDiD``
     - Never-treated units, and every treated cohort (the cohort itself
       included) in its own periods before treatment
     - All but the first period in the data
     - None
     - Change from the first period in the data, not from event time ``-1``
   * - ``WooldridgeDiD``
     - Not-yet-treated and never-treated units
     - From 0
     - None
     - Not reported
   * - ``StackedDiD``
     - Not-yet-treated and never-treated units
     - ``-1`` to 1
     - ``-1``
     - Not reported beyond the reference row
   * - ``LPDiD``
     - Not-yet-treated and never-treated units
     - ``-2`` to 0
     - ``-1``
     - Change from the last period before treatment, against the comparison
       group

For ``CallawaySantAnna`` and ``SunAbraham``, ``-1`` is the usual reference. When
a cohort or its comparison group has no data there (a gap in the calendar, or a
first treatment after the data end), each class chooses another period by its own rule
or cannot estimate that cohort. ``reference_event_times`` on the result lists
the event times used.

To get pre-period rows from ``WooldridgeDiD``, pass
``WooldridgeDiD(control_group="never_treated")``. To widen the window of
``StackedDiD`` or ``LPDiD``, pass for example
``StackedDiD(kappa_pre=3, kappa_post=2)`` or
``LPDiD(pre_window=4, post_window=4)``. A wider ``StackedDiD`` window can drop
cohorts that are not observed over all of it; a warning names them.

The ``n`` column counts cohorts for ``CallawaySantAnna``, ``SunAbraham`` and
``EfficientDiD`` and observations for ``ImputationDiD``, ``TwoStageDiD``,
``StackedDiD`` and ``LPDiD``. ``WooldridgeDiD`` leaves it empty. ``n_kind`` on
the result says which it is.

``n_bootstrap`` changes the standard errors in the table for every estimator
that has it except ``WooldridgeDiD``, which bootstraps only its overall
estimate (``results_.se``).

.. list-table:: Optional inputs
   :header-rows: 1
   :widths: 18 46 36

   * - Estimator
     - ``covariates``
     - Replicate-weight survey design
   * - ``CallawaySantAnna``
     - Doubly robust adjustment by default
     - Supported
   * - ``SunAbraham``
     - Added to the regression
     - Supported
   * - ``ImputationDiD``
     - Added to the model of untreated outcomes
     - Supported, without pre-period rows (see above)
   * - ``TwoStageDiD``
     - Same as ``ImputationDiD``
     - Supported
   * - ``EfficientDiD``
     - Doubly robust adjustment; must not vary over time within a unit
     - Supported
   * - ``WooldridgeDiD``
     - Refused. Call the class with ``exovar=``, ``xtvar=`` or ``xgvar=``
     - Refused
   * - ``StackedDiD``
     - Refused by name. ``StackedDiD(balance="entropy")`` uses them to balance
       the controls
     - Supported
   * - ``LPDiD``
     - Added to the regression at each event time
     - Refused

Reading a comparison
--------------------

- Pre-period rows that look alike are not the same quantity, as the table
  above shows. Do not rank estimators by how flat those rows are.
- Agreement is informative only when the estimators differ in their
  assumptions or data. ``CallawaySantAnna`` and ``SunAbraham`` with
  never-treated controls and no covariates have the same point estimates by
  arithmetic when the panel is balanced and every cohort's base period is event
  time ``-1``. That agreement is no evidence for either.
- Report every estimator you ran. Choosing one after seeing the results is a
  specification search. :class:`~diff_diff.FitLedger` keeps the list for you:
  each ``event_study`` call inside it records one entry.

``compute_honest_did``, ``compute_pretrends_power`` and ``compute_mdv`` accept
results of ``CallawaySantAnna`` and ``StackedDiD`` only. Pass the name
``"CallawaySantAnna"``, which measures each cohort from a fixed base period, or a
``StackedDiD`` instance with ``kappa_pre=2`` or more. Not every such table can
be used: each function checks the table it is given, and its error says what is
wrong. One case is cohorts whose base periods fall at different event times,
because of a gap in the calendar or a cohort first treated after the data end.
See :doc:`honest_did` and :doc:`pretrends`.

Column requirements
-------------------

``time`` and ``first_treat`` must hold whole numbers, and ``first_treat`` must
be constant within a unit. Code never-treated units ``0`` or ``np.inf``; both
mean the same for every estimator here. Number the periods first if yours are
dates or strings. The following are refused before any fit, because the
estimators read them differently or would use different samples:

- a missing unit, period or cohort;
- dates, strings, categories or fractional labels in ``time`` or
  ``first_treat``;
- labels at or above ``2**53`` in size, or that far apart;
- a negative cohort, and a ``0`` code when some periods are below 0;
- a ``first_treat`` that varies within a unit, such as a 0/1 treatment column.

``LPDiD`` takes a 0/1 treatment column, which is derived from ``first_treat``.
It cannot show treatment that ends, so an instance with ``non_absorbing=`` is
refused; call ``LPDiD`` with your own treatment column. Such a column also dates
adoption at the first period a unit is observed treated, so two configurations are refused on panels where that would be wrong:
``pmd="max"`` when a treated unit has rows before and after its adoption period
but none in it, and
``control_group="never_treated"`` when a unit adopts after its last observed
period.

See also
--------

- :doc:`results` for the event-study container
- :doc:`fit_ledger` for a record of the estimators you tried
- :doc:`../tutorials/02_staggered_did` for a worked comparison

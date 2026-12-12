Results Classes
===============

Dataclass containers for estimation results from various estimators.

.. module:: diff_diff.results

DiDResults
----------

Results from basic DifferenceInDifferences estimation.

.. autoclass:: diff_diff.DiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Attributes

   .. autosummary::

      ~DiDResults.att
      ~DiDResults.se
      ~DiDResults.t_stat
      ~DiDResults.p_value
      ~DiDResults.conf_int
      ~DiDResults.n_obs
      ~DiDResults.is_significant
      ~DiDResults.significance_stars

   .. rubric:: Methods

   .. autosummary::

      ~DiDResults.summary
      ~DiDResults.to_dict
      ~DiDResults.to_dataframe

SyntheticDiDResults
-------------------

Results from SyntheticDiD estimation.

.. autoclass:: diff_diff.SyntheticDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Attributes

   .. autosummary::

      ~SyntheticDiDResults.att
      ~SyntheticDiDResults.unit_weights
      ~SyntheticDiDResults.time_weights

Results-contract foundations
----------------------------

Shared result bases. ``BaseResults`` is the estimator-results base;
``Diagnostic`` marks diagnostic result containers (which carry no
inference row); ``EventStudyResults`` is the unified per-event-time
representation. Per-period effects are read from
``EventStudyResults.to_dataframe()`` - one row per ``event_time``, reference
row included - or from the columnar arrays.

.. versionchanged:: 4.0
   ``MultiPeriodDiDResults.period_effects`` was removed with no successor
   attribute; use ``EventStudyResults.to_dataframe()``.

.. autoclass:: diff_diff.BaseResults
   :no-index:
   :members:
   :show-inheritance:

.. autoclass:: diff_diff.Diagnostic
   :no-index:
   :members:
   :show-inheritance:

.. autoclass:: diff_diff.EventStudyResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: diff_diff.AggregationResult
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

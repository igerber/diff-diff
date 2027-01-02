Estimators
==========

Core estimator classes for Difference-in-Differences analysis.

The main estimators module (``diff_diff.estimators``) contains the base class
``DifferenceInDifferences``. Additional estimators are organized in separate
modules for maintainability:

- ``diff_diff.twfe`` - ``TwoWayFixedEffects`` estimator
- ``diff_diff.synthetic_did`` - ``SyntheticDiD`` estimator

All estimators are re-exported from ``diff_diff.estimators`` and ``diff_diff``
for backward compatibility, so you can import any of them using:

.. code-block:: python

    from diff_diff import DifferenceInDifferences, TwoWayFixedEffects, SyntheticDiD

Most estimators have short aliases (``TROP`` already uses its short canonical name;
``Bacon`` is the alias of the :class:`~diff_diff.BaconDecomposition` diagnostic, see
:doc:`bacon`):

.. code-block:: python

    from diff_diff import DiD, TWFE, SDiD, CS, SA, BJS, DDD, SCM, Bacon

.. module:: diff_diff.estimators

DifferenceInDifferences (alias: ``DiD``)
----------------------------------------

Basic 2x2 DiD estimator.

``DifferenceInDifferences.predict()`` is present for sklearn-like
discoverability, but out-of-sample prediction is not currently supported. Use
``results_.fitted_values`` for fitted training-data predictions until a broader
post-estimation result-object contract is designed.

A standard error at the rounding level of the outcome (positive, but at most
``1e-12`` of its largest magnitude, as on data without noise) is reported as NaN
with its t-statistic, p-value and confidence interval, and one
``RuntimeWarning`` names the affected estimates. The point estimates are kept.
This covers ``DifferenceInDifferences``, ``TwoWayFixedEffects`` (static and
event-study mode) and ``SyntheticDiD``, where a withheld placebo standard error also
makes the placebo p-value NaN. With ``survey_design=``, data without noise can still give
finite inference.

**One cluster or unit on a side.** When the treated or the comparison side of an estimate,
in its target periods or at its baseline, is a single cluster or unit, the data do not show
how that side varies and a standard error would be several times too small. The estimate is
kept; its standard error, t-statistic, p-value and confidence interval are NaN, and one
``UserWarning`` names it. This holds for every variance option, the wild cluster
bootstrap included, except replicate weights: those fits are not checked, and their standard
error is then far too small. Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt. When all data are in one cluster, a
cluster-robust fit raises ``ValueError``.
``DifferenceInDifferences`` knows the units only when ``unit=``,
``cluster=`` or the PSU of a survey design names them. If you pass ``unit=`` and the column
is absent, ``fit()`` raises ``ValueError`` naming it. For one treated unit use :class:`~diff_diff.SyntheticControl` with
placebo tests, :class:`~diff_diff.SyntheticDiD` with the placebo variance, or
``LWDiD(vcov_type="classical")`` without a bootstrap. Two or three clusters on a side are not withheld, and their
standard errors are still too small. Fixed effects (``absorb=``, ``fixed_effects=``) that leave
a single unit to identify the effect count as well: for example when all other treated units move
to another location as treatment starts. Covariates that do so are not seen.

.. autoclass:: diff_diff.DifferenceInDifferences
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~DifferenceInDifferences.fit
      ~DifferenceInDifferences.predict
      ~DifferenceInDifferences.get_params
      ~DifferenceInDifferences.set_params

TwoWayFixedEffects (alias: ``TWFE``)
-------------------------------------

Panel DiD with unit and time fixed effects. ``fit(..., event_study=True,
spec="pooled" | "within", post_periods=, reference_period=)`` is the
event-study mode with period-specific treatment effects, returning an
:class:`~diff_diff.EventStudyResults`.

With one primary sampling unit (PSU) per stratum, Taylor linearization gives
``df_survey = 0``. Both event-study specifications warn and report NaN for
t-statistics, p-values and confidence intervals. The estimates and any
available standard errors are kept. Setting ``lonely_psu="adjust"`` can give
finite standard errors but adds no degrees of freedom.

.. versionchanged:: 4.0
   The ``MultiPeriodDiD`` class was removed; ``spec="pooled"`` runs its design.

.. module:: diff_diff.twfe

.. autoclass:: diff_diff.TwoWayFixedEffects
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

SyntheticDiD (alias: ``SDiD``)
------------------------------

Synthetic control combined with DiD (Arkhangelsky et al. 2021).

.. module:: diff_diff.synthetic_did

.. autoclass:: diff_diff.SyntheticDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

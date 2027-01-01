Stacked Difference-in-Differences
==================================

Stacked DiD estimator for staggered adoption designs with corrective Q-weights.

This module implements the methodology from Wing, Freedman & Hollingsworth (2024),
which addresses bias in naive stacked DiD regressions by:

1. **Constructing sub-experiments**: One per adoption cohort with clean controls
2. **Applying corrective Q-weights**: Ensures proper weighting of treatment and
   control group trends across sub-experiments
3. **Running weighted event-study regression**: WLS with Q-weights identifies
   the "trimmed aggregate ATT"

**When to use Stacked DiD:**

- Staggered adoption design with multiple treatment cohorts
- Want an intuitive sub-experiment-based approach (vs. aggregation methods)
- Desire compositional balance: treatment group composition fixed across event times
- Need direct access to the stacked dataset for custom analysis

**Reference:** Wing, C., Freedman, S. M., & Hollingsworth, A. (2024). Stacked
Difference-in-Differences. *NBER Working Paper* 32054.
`<http://www.nber.org/papers/w32054>`_

StackedDiD
----------

Main estimator class for Stacked Difference-in-Differences.

A standard error at the rounding level of the outcome (positive, but at most
``1e-12`` of its largest magnitude, as on data without noise) is reported as NaN
with its t-statistic, p-value and confidence interval, and one
``RuntimeWarning`` names the affected estimates. The point estimates are kept.
A withheld event time also leaves the event-study covariance. With
``survey_design=``, data without noise can still give finite inference.

**One unit on a side.** When the treated units of the stack, or the clean controls of any one
sub-experiment, are a single unit (a single PSU under ``survey_design=``), the data do not show
how that side varies. The estimates are kept and all inference is NaN, with one ``UserWarning``.
Under a survey design only the PSUs that the variance uses count.
Those that ``lonely_psu="remove"`` leaves out (alone in their stratum) do not, and neither do
certainty or full-census PSUs, except that a side in such PSUs only is exempt. Fits with
replicate weights are not checked: their standard error is then far too small.

.. autoclass:: diff_diff.StackedDiD
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:
   :inherited-members:

   .. rubric:: Methods

   .. autosummary::

      ~StackedDiD.fit
      ~StackedDiD.get_params
      ~StackedDiD.set_params

StackedDiDResults
-----------------

Results container for Stacked DiD estimation.

.. autoclass:: diff_diff.StackedDiDResults
   :no-index:
   :members:
   :undoc-members:
   :show-inheritance:

   .. rubric:: Methods

   .. autosummary::

      ~StackedDiDResults.aggregate
      ~StackedDiDResults.summary
      ~StackedDiDResults.print_summary
      ~StackedDiDResults.to_dataframe

Example Usage
-------------

Basic usage::

    from diff_diff import StackedDiD, generate_staggered_data

    data = generate_staggered_data(n_units=200, n_periods=12,
                                    cohort_periods=[4, 6, 8], seed=42)

    est = StackedDiD(kappa_pre=2, kappa_post=2)
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')
    results.print_summary()

    # The event-study surface is always computed;
    # view it post-fit as the unified container:
    es = results.aggregate('event_study')
    simple = results.aggregate('simple')

Accessing the stacked dataset::

    # The stacked data is available for custom analysis
    stacked = results.stacked_data
    print(stacked[['unit', 'period', '_sub_exp', '_event_time', '_D_sa', '_Q_weight']].head())

The working columns ``_sub_exp``, ``_event_time``, ``_D_sa``, ``_Q_weight`` (and
``_b_sa`` when balancing) keep these names unless the input data already has a
column of that name; then the working column takes the name with ``_`` appended
(as many times as it takes to be free), and the user's column keeps its name. Its
values are those the stack holds for every input column: the cohort column, for
example, codes never-treated units as ``inf`` whether the input used ``0`` or ``inf``.

Different weighting schemes. Each fixes the share with which a sub-experiment
enters the aggregate (Wing et al. 2024, Table 1): the share of treated units
(``'aggregate'``, the default), of the treated units' population
(``'population'``) or of all units (``'sample_share'``). Treated and control
rows are both weighted so that each arm carries that share; under
``survey_design=`` the shares are formed from survey-weighted unit masses::

    # Population-weighted ATT (requires population column)
    est = StackedDiD(kappa_pre=2, kappa_post=2, weighting='population')
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat',
                      population='pop_size')

    # Sample-share weighted ATT
    est = StackedDiD(kappa_pre=2, kappa_post=2, weighting='sample_share')
    results = est.fit(data, outcome='outcome', unit='unit',
                      time='period', first_treat='first_treat')

Comparison with Other Staggered Estimators
------------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Feature
     - Stacked DiD
     - Callaway-Sant'Anna
   * - Approach
     - Pooled WLS on stacked sub-experiments
     - Separate group-time regressions
   * - Compositional balance
     - Enforced by IC1/IC2 trimming and by keeping, in each sub-experiment, only the units observed at every event time of its window (excluded units are reported in a warning)
     - Via balanced event study aggregation
   * - Target parameter
     - Trimmed aggregate ATT
     - Weighted average of ATT(g,t)
   * - Custom analysis
     - Full stacked dataset accessible
     - Group-time effects accessible
   * - Covariates
     - Entropy balancing via ``balance="entropy"`` + ``fit(covariates=...)`` (CBWSDID, Ustyuzhanin 2026); requires ``weighting="aggregate"``, no ``survey_design``. Means match to ``1e-8`` standard deviations along uncorrelated linear combinations that span the covariates, in any units; a covariate or combination that does not vary among a cohort's controls must equal the treated mean
     - Supported (OR, IPW, DR)
